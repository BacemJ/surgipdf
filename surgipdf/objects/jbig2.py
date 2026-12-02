"""Handler for /JBIG2Decode streams: fast-skips <= 350 DPI, resamples only if > 350 DPI."""

from __future__ import annotations

import pikepdf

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


class JBIG2Handler(ObjectHandler):
    """Handles /JBIG2Decode image streams."""

    format_name = "JBIG2Decode"

    def can_handle(self, stream: pikepdf.Stream, filters: list[str]) -> bool:
        return "/JBIG2Decode" in filters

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

        # Fast-Skip Gate (Step 1): already optimal JBIG2 <= max_dpi
        if new_shape is None:
            return ObjectResult(
                object_id=obj_id,
                category="smask" if is_smask else "image",
                source_format=self.format_name,
                target_codec="skip",
                decision="skipped",
                bytes_before=raw_len,
                bytes_after=raw_len,
                reason="already optimal JBIG2Decode <= max_dpi",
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

        work_pixels = resample_pixels(pixels, new_shape[0], new_shape[1], is_binary=True)
        is_imagemask = bool(stream.get("/ImageMask", False))
        candidate = route_and_encode(
            work_pixels,
            ctx,
            min_dpi=ctx.config.max_dpi,
            is_smask=is_smask,
            is_imagemask=is_imagemask,
        )
        decision, after_len, reason = commit_with_rollback(
            stream,
            candidate,
            raw_len,
            force_downsample=True,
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
            downsampled=decision == "transformed",
        )

