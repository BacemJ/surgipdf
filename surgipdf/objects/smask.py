"""Handler for /SMask soft transparency mask Image XObjects."""

from __future__ import annotations

import pikepdf

from surgipdf.objects.base import (
    ObjectContext,
    ObjectHandler,
    ObjectResult,
    get_filter_chain,
    process_decoded_raster,
)


class SMaskHandler(ObjectHandler):
    """Optimizes /SMask transparency channels independently (JBIG2 binary or JPX/Flate alpha)."""

    format_name = "SMask"

    def can_handle(self, stream: pikepdf.Stream, filters: list[str]) -> bool:
        # Dispatched explicitly for /SMask objects by ObjectRegistry
        return stream.get("/Subtype") == pikepdf.Name.Image

    def process(
        self,
        stream: pikepdf.Stream,
        ctx: ObjectContext,
        min_dpi: float | None = None,
        is_smask: bool = True,
    ) -> ObjectResult:
        filters = get_filter_chain(stream)
        src_fmt = "+".join(f.lstrip("/") for f in filters) if filters else "Raw"
        obj_id = f"{stream.objgen[0]}:{stream.objgen[1]}"
        raw_len = len(stream.read_raw_bytes())

        # Fast-skip already-optimal JBIG2/JPX SMask if <= max_dpi
        w = int(stream.get("/Width", 0))
        h = int(stream.get("/Height", 0))
        needs_downsample = (
            min_dpi is not None
            and min_dpi > ctx.config.max_dpi + 0.5
            and w > 1
            and h > 1
        )
        if (
            not needs_downsample
            and filters
            and filters[-1] in ("/JBIG2Decode", "/JPXDecode")
            and not ctx.config.use_future_jxl
        ):
            return ObjectResult(
                object_id=obj_id,
                category="smask",
                source_format=src_fmt,
                target_codec="skip",
                decision="skipped",
                bytes_before=raw_len,
                bytes_after=raw_len,
                reason=f"already optimal SMask ({src_fmt})",
                min_dpi=min_dpi,
            )

        return process_decoded_raster(
            stream,
            ctx,
            source_format=src_fmt,
            min_dpi=min_dpi,
            is_smask=True,
        )

