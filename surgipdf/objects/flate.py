"""Handler for /FlateDecode and uncompressed raw image streams."""

from __future__ import annotations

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


def _is_already_minimal_indexed_flate(
    stream: pikepdf.Stream, raw_len: int, w: int, h: int, minimal_bytes: int
) -> bool:
    if raw_len <= minimal_bytes:
        return True
    cs = stream.get("/ColorSpace")
    bpc = int(stream.get("/BitsPerComponent", 8))
    if isinstance(cs, pikepdf.Array) and len(cs) >= 3 and cs[0] == pikepdf.Name.Indexed:
        hival = int(cs[2])
        needed_bpc = 1 if hival <= 1 else (2 if hival <= 3 else (4 if hival <= 15 else 8))
        dp = stream.get("/DecodeParms")
        has_pred = isinstance(dp, pikepdf.Dictionary) and int(dp.get("/Predictor", 1)) >= 10
        bytes_per_px = raw_len / max(1, w * h)
        # Skip only if bit depth is already tight, predictor is already applied, and tiny
        if bpc <= needed_bpc and has_pred and bytes_per_px <= 0.12:
            return True
    return False


class FlateHandler(ObjectHandler):
    """Handles /FlateDecode and unfiltered raw raster streams."""

    format_name = "FlateDecode"

    def can_handle(self, stream: pikepdf.Stream, filters: list[str]) -> bool:
        return len(filters) == 0 or "/FlateDecode" in filters

    def process(
        self,
        stream: pikepdf.Stream,
        ctx: ObjectContext,
        min_dpi: float | None = None,
        is_smask: bool = False,
    ) -> ObjectResult:
        obj_id = f"{stream.objgen[0]}:{stream.objgen[1]}"
        raw_len = len(stream.read_raw_bytes())
        w = int(stream.get("/Width", 0))
        h = int(stream.get("/Height", 0))
        new_shape = compute_downsampled_shape(w, h, min_dpi, ctx.config.max_dpi)
        needs_downsample = new_shape is not None
        src_fmt = "FlateDecode" if "/Filter" in stream else "Raw"

        if (
            not needs_downsample
            and src_fmt == "FlateDecode"
            and _is_already_minimal_indexed_flate(
                stream, raw_len, w, h, ctx.config.flate_minimal_bytes
            )
        ):
            return ObjectResult(
                object_id=obj_id,
                category="smask" if is_smask else "image",
                source_format=src_fmt,
                target_codec="skip",
                decision="skipped",
                bytes_before=raw_len,
                bytes_after=raw_len,
                reason="already minimal Indexed FlateDecode",
                min_dpi=min_dpi,
            )

        pixels = decode_image_stream(stream, ctx.mupdf_doc)
        if pixels is None:
            return ObjectResult(
                object_id=obj_id,
                category="smask" if is_smask else "image",
                source_format=src_fmt,
                target_codec="skip",
                decision="skipped",
                bytes_before=raw_len,
                bytes_after=raw_len,
                reason="decode failed",
                min_dpi=min_dpi,
            )

        cls_res = ctx.classifier.classify(pixels, is_smask=is_smask, min_dpi=min_dpi)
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
            source_format=src_fmt,
            target_codec=candidate.codec_name if decision == "transformed" else src_fmt,
            decision=decision,
            bytes_before=raw_len,
            bytes_after=after_len,
            reason=reason,
            min_dpi=min_dpi,
            downsampled=needs_downsample and decision == "transformed",
        )

