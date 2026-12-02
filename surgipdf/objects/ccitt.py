"""Handler for /CCITTFaxDecode (Group 3/4) streams: upgrades 1-bit fax to JBIG2."""

from __future__ import annotations

import pikepdf

from surgipdf.objects.base import (
    ObjectContext,
    ObjectHandler,
    ObjectResult,
    process_decoded_raster,
)


class CCITTHandler(ObjectHandler):
    """Handles /CCITTFaxDecode image streams."""

    format_name = "CCITTFaxDecode"

    def can_handle(self, stream: pikepdf.Stream, filters: list[str]) -> bool:
        return "/CCITTFaxDecode" in filters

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
            force_binary=True,
        )

