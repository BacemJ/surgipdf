"""Handler for /DCTDecode (JPEG) streams: avoids generation loss, catches false-RGB scans."""

from __future__ import annotations

import numpy as np
import pikepdf

from surgipdf.analyzers.image_classifier import ImageBucket
from surgipdf.objects.base import (
    ObjectContext,
    ObjectHandler,
    ObjectResult,
    commit_with_rollback,
    compute_downsampled_shape,
    decode_image_stream,
    resample_pixels,
    route_and_encode,
)


class JPEGHandler(ObjectHandler):
    """Handles /DCTDecode image streams."""

    format_name = "DCTDecode"

    def can_handle(self, stream: pikepdf.Stream, filters: list[str]) -> bool:
        return "/DCTDecode" in filters

    def process(
        self,
        stream: pikepdf.Stream,
        ctx: ObjectContext,
        min_dpi: float | None = None,
        is_smask: bool = False,
    ) -> ObjectResult:
        obj_id = f"{stream.objgen[0]}:{stream.objgen[1]}"
        raw_bytes = stream.read_raw_bytes()
        raw_len = len(raw_bytes)
        w = int(stream.get("/Width", 0))
        h = int(stream.get("/Height", 0))
        bpp = (raw_len * 8.0) / max(1, w * h)

        new_shape = compute_downsampled_shape(w, h, min_dpi, ctx.config.max_dpi)
        needs_downsample = new_shape is not None

        pixels = decode_image_stream(stream, ctx.mupdf_doc)
        if pixels is None:
            return ObjectResult(
                object_id=obj_id,
                category="image",
                source_format=self.format_name,
                target_codec="keep",
                decision="skipped",
                bytes_before=raw_len,
                bytes_after=raw_len,
                reason="decode failed",
                min_dpi=min_dpi,
            )

        cls_res = ctx.classifier.classify(pixels, is_smask=is_smask, min_dpi=min_dpi)

        # Step 1: Fast-Skip Gate (Invariant 3: zero generation loss on healthy JPEGs)
        if (
            not needs_downsample
            and bpp <= ctx.config.jpeg_skip_bpp
            and cls_res.bucket != ImageBucket.MONO_1BIT
            and not is_smask
            and not ctx.config.use_future_jxl
        ):
            return ObjectResult(
                object_id=obj_id,
                category="image",
                source_format=self.format_name,
                target_codec="skip",
                decision="skipped",
                bytes_before=raw_len,
                bytes_after=raw_len,
                reason=f"healthy JPEG (bpp={bpp:.2f} <= {ctx.config.jpeg_skip_bpp})",
                min_dpi=min_dpi,
            )

        work_pixels = pixels
        if needs_downsample and new_shape is not None:
            work_pixels = resample_pixels(
                pixels,
                new_shape[0],
                new_shape[1],
                is_binary=(cls_res.bucket == ImageBucket.MONO_1BIT),
            )
            cls_res = ctx.classifier.classify(
                work_pixels, is_smask=is_smask, min_dpi=ctx.config.max_dpi
            )

        # If not downsampling and not disguised 1-bit / indexed / future-JXL, skip low-risk photo
        # recompression unless high-bitrate JPEG (> jpeg_skip_bpp) where JPX saves substantially.
        is_imagemask = bool(stream.get("/ImageMask", False))
        candidate = route_and_encode(
            work_pixels,
            ctx,
            classification=cls_res,
            min_dpi=min_dpi,
            is_smask=is_smask,
            is_imagemask=is_imagemask,
        )

        decision, after_len, reason = commit_with_rollback(
            stream,
            candidate,
            raw_len,
            force_downsample=needs_downsample,
            preserve_imagemask=is_imagemask,
        )
        return ObjectResult(
            object_id=obj_id,
            category="smask" if is_smask else "image",
            source_format=self.format_name,
            target_codec=candidate.codec_name if decision == "transformed" else self.format_name,
            decision=decision,
            bytes_before=raw_len,
            bytes_after=after_len,
            reason=reason,
            min_dpi=min_dpi,
            downsampled=needs_downsample and decision == "transformed",
        )

