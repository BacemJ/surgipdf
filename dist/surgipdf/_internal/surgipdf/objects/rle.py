"""Handler for legacy /RunLengthDecode raster streams."""

from __future__ import annotations

import pikepdf

from surgipdf.objects.base import (
    ObjectContext,
    ObjectHandler,
    ObjectResult,
    process_decoded_raster,
)


class RLEHandler(ObjectHandler):
    """Handles /RunLengthDecode image streams."""

    format_name = "RunLengthDecode"

    def can_handle(self, stream: pikepdf.Stream, filters: list[str]) -> bool:
        return "/RunLengthDecode" in filters

    def process(
        self,
        stream: pikepdf.Stream,
        ctx: ObjectContext,
        min_dpi: float | None = None,
        is_smask: bool = False,
    ) -> ObjectResult:
        return process_decoded_raster(
            stream,
            ctx,
            source_format=self.format_name,
            min_dpi=min_dpi,
            is_smask=is_smask,
        )

