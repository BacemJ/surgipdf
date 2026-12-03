"""Handler for /JPXDecode (JPEG 2000) streams."""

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


def _is_lossless_j2k_53(raw_bytes: bytes) -> bool:
    """Detect JPEG 2000 COD marker (FF 52) irreversible=0 (5-3 reversible wavelet)."""
    idx = raw_bytes.find(b"\xff\x52")
    if idx < 0 or idx + 12 >= len(raw_bytes):
        return False
    # COD segment: FF 52 | Lcod(2) | Scod(1) | SGcod: Prog(1), Layers(2), MCT(1) | SPcod: decomp(1), xcb(1), ycb(1), cbstyle(1), transform(1)
    # Transform byte is at offset idx + 13 (0 = 9-7 irreversible, 1 = 5-3 reversible)
    if idx + 13 < len(raw_bytes):
        return raw_bytes[idx + 13] == 1
    return False


class JP2Handler(ObjectHandler):
    """Handles /JPXDecode image streams."""

    format_name = "JPXDecode"

    def can_handle(self, stream: pikepdf.Stream, filters: list[str]) -> bool:
        return "/JPXDecode" in filters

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
        new_shape = compute_downsampled_shape(w, h, min_dpi, ctx.config.max_dpi)
        needs_downsample = new_shape is not None
        lossless_53 = _is_lossless_j2k_53(raw_bytes)

        # Fast-Skip Gate: optimal lossy JPX <= 350 DPI (unless future JXL toggle)
        if not needs_downsample and not lossless_53 and not ctx.config.use_future_jxl:
            return ObjectResult(
                object_id=obj_id,
                category="smask" if is_smask else "image",
                source_format=self.format_name,
                target_codec="skip",
                decision="skipped",
                bytes_before=raw_len,
                bytes_after=raw_len,
                reason="already optimal JPXDecode <= max_dpi",
                min_dpi=min_dpi,
            )

        pixels = decode_image_stream(stream, ctx.mupdf_doc)
        if pixels is None:
            return ObjectResult(
                object_id=obj_id,
                category="smask" if is_smask else "image",
                source_format=self.format_name,
                target_codec="skip",
                decision="skipped",
                bytes_before=raw_len,
                bytes_after=raw_len,
                reason="decode failed",
                min_dpi=min_dpi,
            )

        cls_res = ctx.classifier.classify(pixels, is_smask=is_smask, min_dpi=min_dpi)

        # If lossless 5-3 JP2 and it is actually a photo (not 1-bit/UI), skip if not downsampling
        if (
            not needs_downsample
            and lossless_53
            and cls_res.bucket == ImageBucket.CONTINUOUS_TONE
            and not ctx.config.use_future_jxl
        ):
            # Convert bloated lossless 5-3 photo to visually lossless 9-7 JPX only if strictly smaller
            pass
        elif (
            not needs_downsample
            and not ctx.config.use_future_jxl
            and cls_res.bucket not in (ImageBucket.MONO_1BIT, ImageBucket.INDEXED_LOW_BIT)
            and not lossless_53
        ):
            return ObjectResult(
                object_id=obj_id,
                category="smask" if is_smask else "image",
                source_format=self.format_name,
                target_codec="skip",
                decision="skipped",
                bytes_before=raw_len,
                bytes_after=raw_len,
                reason="optimal JPX continuous-tone",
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

