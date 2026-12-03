"""Main 7-stage SurgiPDF compression orchestrator."""

from __future__ import annotations

import io
import math
import os
import shutil
import tempfile
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import pikepdf
import pymupdf

from surgipdf.analyzers.ctm_dpi import CTMDpiMapper
from surgipdf.analyzers.image_classifier import ImageBucket, ImageClassifier
from surgipdf.analyzers.pdf_auditor import AuditReport, PDFAuditor
from surgipdf.codecs.flate_indexed import FlateIndexedCodec
from surgipdf.codecs.future_codecs import BrotliCodec, JPEGXLCodec
from surgipdf.codecs.jbig2_codec import JBIG2Codec
from surgipdf.codecs.jp2_codec import JP2Codec
from surgipdf.config import CompressionConfig
from surgipdf.metrics import compute_ms_ssim, compute_psnr_db
from surgipdf.objects.base import ObjectContext, decode_image_stream, get_filter_chain
from surgipdf.objects.fonts import FontOptimizer
from surgipdf.objects.icc_profile import ICCProfileOptimizer
from surgipdf.objects.registry import ObjectRegistry
from surgipdf.objects.vectors import VectorContentOptimizer
from surgipdf.optimizers.deduplicator import GlobalDeduplicator
from surgipdf.optimizers.mrc_segmenter import MRCSegmenter
from surgipdf.optimizers.structure import StructureOptimizer
from surgipdf.telemetry import (
    ObjectEvent,
    PerceptualAuditResult,
    PipelineTelemetry,
    StageTelemetry,
    StageTimer,
)


class SurgiPDFPipeline:
    """7-stage surgical PDF compression pipeline."""

    def __init__(self, config: CompressionConfig | None = None) -> None:
        self.config = config or CompressionConfig()

    def audit(self, input_path: str | Path) -> AuditReport:
        """Run pre-flight audit without modifying the PDF."""
        in_path = Path(input_path)
        size = in_path.stat().st_size
        with pikepdf.open(in_path) as pdf:
            return PDFAuditor().audit(pdf, file_size_bytes=size, max_dpi=self.config.max_dpi)

    def compress(
        self,
        input_path: str | Path,
        output_path: str | Path,
        on_stage: Callable[[int, int, StageTelemetry], None] | None = None,
        on_detail: Callable[[str], None] | None = None,
    ) -> PipelineTelemetry:
        """Execute Stages 0-6 and write optimized PDF to output_path."""
        in_path = Path(input_path)
        out_path = Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        input_bytes = in_path.stat().st_size
        in_place = in_path.resolve() == out_path.resolve()

        telemetry = PipelineTelemetry(
            input_path=str(in_path),
            output_path=str(out_path),
            profile=self.config.profile.value,
            input_bytes=input_bytes,
        )

        tmp_path: Path | None = None
        if in_place:
            fd, tmp_name = tempfile.mkstemp(
                dir=out_path.parent,
                prefix=f".{out_path.stem}.",
                suffix=".surgipdf.tmp.pdf",
            )
            os.close(fd)
            tmp_path = Path(tmp_name)
            stage_out_path = tmp_path
        else:
            stage_out_path = out_path

        total_stages = 7

        def _emit_stage(idx: int, st: StageTelemetry) -> None:
            telemetry.stages.append(st)
            if on_stage is not None:
                on_stage(idx, total_stages, st)

        rolled_back_in_place = False
        try:
            with StageTimer() as total_timer:
                with pikepdf.open(in_path) as pdf:
                    # Stage 0: Pre-Flight & True Rendered DPI Mapping
                    with StageTimer() as t0:
                        dpi_result = CTMDpiMapper().analyze(pdf)
                    _emit_stage(
                        1,
                        StageTelemetry(
                            stage="Stage 0: Pre-Flight & DPI Mapping",
                            duration_ms=t0.elapsed_ms,
                            objects_processed=len(dpi_result.min_dpi),
                            notes={"mapped_images": len(dpi_result.min_dpi)},
                        ),
                    )

                    # Stage 1: Structural Purge & Garbage Collection
                    struct_opt = StructureOptimizer(self.config)
                    with StageTimer() as t1:
                        s1_events = struct_opt.purge(pdf)
                    telemetry.events.extend(s1_events)
                    _emit_stage(
                        2,
                        _summarize_stage("Stage 1: Structural Purge", t1.elapsed_ms, s1_events),
                    )

                    # Stage 2: Global SHA-256 Deduplication & ICC Optimization
                    with StageTimer() as t2:
                        icc_events = ICCProfileOptimizer(self.config).optimize(pdf)
                        dedup_events = GlobalDeduplicator(self.config).deduplicate(pdf)
                        s2_events = icc_events + dedup_events
                    telemetry.events.extend(s2_events)
                    s2_stage = _summarize_stage("Stage 2: SHA-256 Dedup & ICC", t2.elapsed_ms, s2_events)
                    s2_stage.notes = {
                        "dedup_canonical": len({e.target_codec for e in dedup_events}),
                        "dedup_unified": len(dedup_events),
                        "icc_optimized": sum(1 for e in icc_events if e.decision == "transformed"),
                        "icc_skipped": sum(1 for e in icc_events if e.decision == "skipped"),
                    }
                    _emit_stage(3, s2_stage)

                    # Stage 3: Font Subsetting & Merging
                    with StageTimer() as t3:
                        s3_events = FontOptimizer(self.config).optimize(pdf)
                    telemetry.events.extend(s3_events)
                    _emit_stage(
                        4,
                        _summarize_stage("Stage 3: Font Subsetting", t3.elapsed_ms, s3_events),
                    )

                    # Stage 4: Vector & Content Stream Optimization
                    with StageTimer() as t4:
                        s4_events = VectorContentOptimizer(self.config).optimize(pdf)
                    telemetry.events.extend(s4_events)
                    _emit_stage(
                        5,
                        _summarize_stage("Stage 4: Vector & Content Streams", t4.elapsed_ms, s4_events),
                    )

                    # Sync intermediate PDF in memory so pikepdf objgen == PyMuPDF xref
                    # and dead objects from Stages 1-4 are pruned before Stage 5
                    mid_buf = io.BytesIO()
                    pdf.save(
                        mid_buf,
                        compress_streams=True,
                        recompress_flate=False,
                        object_stream_mode=pikepdf.ObjectStreamMode.preserve,
                    )

                # Stage 5: Surgical Raster & MRC Engine
                mid_bytes = mid_buf.getvalue()
                any_downsampled = False
                with pikepdf.open(io.BytesIO(mid_bytes)) as synced_pdf:
                    mupdf_doc = pymupdf.open(stream=mid_bytes, filetype="pdf")
                    try:
                        with StageTimer() as t5:
                            s5_events, any_downsampled = self._run_stage5_rasters(
                                synced_pdf, mupdf_doc, on_detail=on_detail
                            )
                        telemetry.events.extend(s5_events)
                        _emit_stage(
                            6,
                            _summarize_stage("Stage 5: Surgical Raster & MRC", t5.elapsed_ms, s5_events),
                        )
                    finally:
                        mupdf_doc.close()

                    # Stage 6: Final Packaging (/ObjStm & /XRef) & Perceptual Audit
                    with StageTimer() as t6:
                        if on_detail is not None:
                            on_detail("Final Packaging: writing /ObjStm & /XRef...")
                        struct_opt.save_packed(synced_pdf, stage_out_path)
                        out_bytes = stage_out_path.stat().st_size

                        # Micro-PDF safety net: if no image was downsampled and /ObjStm framing
                        # made a tiny file slightly larger, retry without ObjStm or keep input
                        if (
                            out_bytes > input_bytes
                            and not any_downsampled
                            and not self.config.use_future_jxl
                            and not self.config.use_future_brotli
                        ):
                            synced_pdf.save(
                                stage_out_path,
                                object_stream_mode=pikepdf.ObjectStreamMode.preserve,
                                compress_streams=True,
                                recompress_flate=False,
                            )
                            out_bytes = stage_out_path.stat().st_size
                            if out_bytes > input_bytes:
                                if in_place:
                                    rolled_back_in_place = True
                                    out_bytes = input_bytes
                                else:
                                    shutil.copyfile(in_path, stage_out_path)
                                    out_bytes = stage_out_path.stat().st_size

                        if (
                            self.config.verify_perceptual
                            and not self.config.use_future_jxl
                            and not self.config.use_future_brotli
                        ):
                            audit_target = in_path if rolled_back_in_place else stage_out_path
                            telemetry.perceptual_audit = self._run_perceptual_audit(
                                in_path, audit_target, on_detail=on_detail
                            )

                    _emit_stage(
                        7,
                        StageTelemetry(
                            stage="Stage 6: Final Packaging & QA",
                            duration_ms=t6.elapsed_ms,
                            bytes_before=len(mid_bytes),
                            bytes_after=out_bytes,
                        ),
                    )

                if in_place and tmp_path is not None:
                    if rolled_back_in_place:
                        tmp_path.unlink(missing_ok=True)
                    else:
                        os.replace(tmp_path, out_path)

            telemetry.output_bytes = out_path.stat().st_size
            telemetry.total_duration_ms = total_timer.elapsed_ms
            return telemetry
        finally:
            if tmp_path is not None and tmp_path.exists():
                tmp_path.unlink(missing_ok=True)

    def _run_stage5_rasters(
        self,
        pdf: pikepdf.Pdf,
        mupdf_doc: pymupdf.Document,
        on_detail: Callable[[str], None] | None = None,
    ) -> tuple[list[ObjectEvent], bool]:
        events: list[ObjectEvent] = []
        any_downsampled = False
        if not self.config.enable_raster_optimization and not self.config.enable_smask_optimization:
            return events, any_downsampled

        dpi_result = CTMDpiMapper().analyze(pdf)
        ctx = ObjectContext(
            pdf=pdf,
            mupdf_doc=mupdf_doc,
            config=self.config,
            classifier=ImageClassifier(self.config),
            jbig2=JBIG2Codec(
                mode=self.config.jbig2_mode,
                mq_pixel_limit=self.config.jbig2_mq_pixel_limit,
                jbig2enc_path=self.config.jbig2enc_path,
            ),
            jp2=JP2Codec(
                target_psnr_db=self.config.target_psnr_db,
                target_ms_ssim=self.config.target_ms_ssim,
            ),
            flate_indexed=FlateIndexedCodec(zopfli_iterations=self.config.zopfli_iterations),
            jxl=JPEGXLCodec() if self.config.use_future_jxl else None,
            brotli=BrotliCodec() if self.config.use_future_brotli else None,
        )
        registry = ObjectRegistry()
        mrc = MRCSegmenter(self.config) if self.config.enable_mrc else None

        # Collect image streams and SMask streams while avoiding duplicates
        smask_streams: dict[tuple[int, int], pikepdf.Stream] = {}
        image_streams: dict[tuple[int, int], pikepdf.Stream] = {}

        for obj in list(pdf.objects):
            if not isinstance(obj, pikepdf.Stream):
                continue
            if obj.get("/Subtype") != pikepdf.Name.Image:
                continue
            og = obj.objgen
            image_streams[og] = obj
            sm = obj.get("/SMask")
            if isinstance(sm, pikepdf.Stream):
                smask_streams[sm.objgen] = sm

        smask_items = list(smask_streams.items()) if self.config.enable_smask_optimization else []
        raster_items = (
            [(og, img) for og, img in image_streams.items() if og not in smask_streams]
            if self.config.enable_raster_optimization
            else []
        )
        total_rasters = len(smask_items) + len(raster_items)
        processed = 0
        optimized_count = 0
        skipped_count = 0
        rolled_back_count = 0

        def _emit_raster_progress(label: str) -> None:
            if on_detail is None or total_rasters == 0:
                return
            extra = f", {rolled_back_count} rolled back" if rolled_back_count else ""
            on_detail(
                f"[{processed}/{total_rasters}] {label}: "
                f"{optimized_count} optimized, {skipped_count} skipped{extra}"
            )

        def _record_decision(decision: str) -> None:
            nonlocal optimized_count, skipped_count, rolled_back_count
            if decision == "transformed":
                optimized_count += 1
            elif decision == "skipped":
                skipped_count += 1
            elif decision == "rolled_back":
                rolled_back_count += 1

        # Process SMasks first or separately so they aren't double-processed as base images
        for og, sm_stream in smask_items:
            processed += 1
            _emit_raster_progress("SMask")
            min_dpi = dpi_result.get_min_dpi(og)
            res = registry.process_image(sm_stream, ctx, min_dpi=min_dpi, is_smask=True)
            if res.downsampled:
                any_downsampled = True
            _record_decision(res.decision)
            _emit_raster_progress("SMask")
            events.append(
                ObjectEvent(
                    object_id=res.object_id,
                    category=res.category,
                    source_format=res.source_format,
                    target_codec=res.target_codec,
                    decision=res.decision,
                    bytes_before=res.bytes_before,
                    bytes_after=res.bytes_after,
                    reason=res.reason,
                    min_dpi=res.min_dpi,
                    downsampled=res.downsampled,
                )
            )

        for og, img_stream in raster_items:
            processed += 1
            _emit_raster_progress("raster image")
            min_dpi = dpi_result.get_min_dpi(og)

            # Optional MRC check (Phase 5)
            if mrc is not None:
                eligible, mrc_pixels = self._eligible_for_mrc(img_stream, min_dpi, ctx)
                if eligible:
                    mrc_res = mrc.try_segment_stream(
                        img_stream, ctx, min_dpi=min_dpi, predecoded_pixels=mrc_pixels
                    )
                    if mrc_res is not None:
                        if mrc_res.downsampled:
                            any_downsampled = True
                        _record_decision(mrc_res.decision)
                        _emit_raster_progress("raster image")
                        events.append(
                            ObjectEvent(
                                object_id=mrc_res.object_id,
                                category=mrc_res.category,
                                source_format=mrc_res.source_format,
                                target_codec=mrc_res.target_codec,
                                decision=mrc_res.decision,
                                bytes_before=mrc_res.bytes_before,
                                bytes_after=mrc_res.bytes_after,
                                reason=mrc_res.reason,
                                min_dpi=mrc_res.min_dpi,
                                downsampled=mrc_res.downsampled,
                            )
                        )
                        continue

            res = registry.process_image(img_stream, ctx, min_dpi=min_dpi, is_smask=False)
            if res.downsampled:
                any_downsampled = True
            _record_decision(res.decision)
            _emit_raster_progress("raster image")
            events.append(
                ObjectEvent(
                    object_id=res.object_id,
                    category=res.category,
                    source_format=res.source_format,
                    target_codec=res.target_codec,
                    decision=res.decision,
                    bytes_before=res.bytes_before,
                    bytes_after=res.bytes_after,
                    reason=res.reason,
                    min_dpi=res.min_dpi,
                    downsampled=res.downsampled,
                )
            )

        return events, any_downsampled

    def _eligible_for_mrc(
        self, stream: pikepdf.Stream, min_dpi: float | None, ctx: ObjectContext
    ) -> tuple[bool, np.ndarray | None]:
        if bool(stream.get("/ImageMask", False)):
            return False, None
        filters = get_filter_chain(stream)
        if filters and filters[-1] == "/JBIG2Decode":
            return False, None
        w = int(stream.get("/Width", 0))
        h = int(stream.get("/Height", 0))
        if min(w, h) < 256:
            return False, None
        if min_dpi is not None and min_dpi < self.config.mrc_min_dpi:
            return False, None
        pixels = decode_image_stream(stream, ctx.mupdf_doc)
        if pixels is None:
            return False, None
        cls_res = ctx.classifier.classify(pixels, is_smask=False, min_dpi=min_dpi)
        if cls_res.bucket == ImageBucket.MIXED_PAGE_MRC:
            return True, pixels
        return False, None

    def _run_perceptual_audit(
        self,
        in_path: Path,
        out_path: Path,
        on_detail: Callable[[str], None] | None = None,
    ) -> PerceptualAuditResult:
        dpi = self.config.qa_render_dpi
        doc_in = pymupdf.open(in_path)
        doc_out = pymupdf.open(out_path)
        try:
            n_pages = min(len(doc_in), len(doc_out))
            per_page: list[dict[str, float]] = []
            ms_ssims: list[float] = []
            psnrs: list[float] = []
            for idx in range(n_pages):
                if on_detail is not None:
                    on_detail(f"[{idx + 1}/{n_pages}] perceptual QA @ {dpi} DPI")
                p1 = doc_in[idx].get_pixmap(dpi=dpi, alpha=False)
                p2 = doc_out[idx].get_pixmap(dpi=dpi, alpha=False)
                a1 = np.frombuffer(p1.samples, dtype=np.uint8).reshape(p1.height, p1.width, p1.n)
                a2 = np.frombuffer(p2.samples, dtype=np.uint8).reshape(p2.height, p2.width, p2.n)
                if a1.shape != a2.shape:
                    # Match dimensions if minor rounding difference
                    mh = min(a1.shape[0], a2.shape[0])
                    mw = min(a1.shape[1], a2.shape[1])
                    a1, a2 = a1[:mh, :mw], a2[:mh, :mw]
                score = compute_ms_ssim(a1, a2)
                psnr = compute_psnr_db(a1, a2)
                ms_ssims.append(score)
                psnrs.append(psnr)
                per_page.append(
                    {
                        "page": idx + 1,
                        "ms_ssim": round(score, 6),
                        "psnr_db": round(psnr, 2) if math.isfinite(psnr) else 999.0,
                    }
                )
            finite_psnrs = [p for p in psnrs if math.isfinite(p)]
            return PerceptualAuditResult(
                pages_checked=n_pages,
                min_ms_ssim=min(ms_ssims) if ms_ssims else 1.0,
                mean_ms_ssim=float(np.mean(ms_ssims)) if ms_ssims else 1.0,
                min_psnr_db=min(psnrs) if psnrs else float("inf"),
                mean_psnr_db=float(np.mean(finite_psnrs)) if finite_psnrs else float("inf"),
                per_page=per_page,
            )
        finally:
            doc_in.close()
            doc_out.close()


def _summarize_stage(
    name: str, duration_ms: float, events: list[ObjectEvent]
) -> StageTelemetry:
    st = StageTelemetry(stage=name, duration_ms=duration_ms)
    for ev in events:
        st.objects_processed += 1
        if ev.decision in ("transformed", "deduplicated", "purged"):
            st.objects_transformed += 1
        elif ev.decision == "skipped":
            st.objects_skipped += 1
        elif ev.decision == "rolled_back":
            st.objects_rolled_back += 1
        st.bytes_before += ev.bytes_before
        st.bytes_after += ev.bytes_after
    return st


def compress_pdf(
    input_path: str | Path,
    output_path: str | Path,
    config: CompressionConfig | None = None,
) -> PipelineTelemetry:
    """Convenience function to run SurgiPDFPipeline on input_path -> output_path."""
    return SurgiPDFPipeline(config=config).compress(input_path, output_path)

