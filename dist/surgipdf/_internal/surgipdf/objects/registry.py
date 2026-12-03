"""Registry routing each PDF Image XObject and /SMask to its original-format handler."""

from __future__ import annotations

import pikepdf

from surgipdf.objects.ascii_filters import unwrap_ascii_stream
from surgipdf.objects.base import (
    ObjectContext,
    ObjectHandler,
    ObjectResult,
    get_filter_chain,
    is_ascii_wrapped,
)
from surgipdf.objects.ccitt import CCITTHandler
from surgipdf.objects.flate import FlateHandler
from surgipdf.objects.jbig2 import JBIG2Handler
from surgipdf.objects.jp2 import JP2Handler
from surgipdf.objects.jpeg import JPEGHandler
from surgipdf.objects.lzw import LZWHandler
from surgipdf.objects.rle import RLEHandler
from surgipdf.objects.smask import SMaskHandler


class ObjectRegistry:
    """Routes PDF image streams by original filter (unwrapping ASCII wrappers first)."""

    def __init__(self) -> None:
        self._handlers: list[ObjectHandler] = [
            JPEGHandler(),
            JP2Handler(),
            JBIG2Handler(),
            CCITTHandler(),
            LZWHandler(),
            RLEHandler(),
            FlateHandler(),
        ]
        self._smask_handler = SMaskHandler()

    def process_image(
        self,
        stream: pikepdf.Stream,
        ctx: ObjectContext,
        min_dpi: float | None = None,
        is_smask: bool = False,
    ) -> ObjectResult:
        """Unwrap ASCII wrappers if needed and dispatch stream to matching handler."""
        obj_id = f"{stream.objgen[0]}:{stream.objgen[1]}"
        orig_len = len(stream.read_raw_bytes())
        filters = get_filter_chain(stream)
        unwrapped_ascii = False

        if is_ascii_wrapped(filters):
            try:
                unwrapped_ascii, _, _ = unwrap_ascii_stream(stream)
                filters = get_filter_chain(stream)
            except Exception:
                pass

        if is_smask:
            res = self._smask_handler.process(stream, ctx, min_dpi=min_dpi, is_smask=True)
            if unwrapped_ascii and res.decision == "skipped":
                res.decision = "transformed"
                res.bytes_before = orig_len
                res.reason = f"ascii-unwrapped ({res.reason})"
            elif unwrapped_ascii:
                res.bytes_before = orig_len
            return res

        for handler in self._handlers:
            if handler.can_handle(stream, filters):
                res = handler.process(stream, ctx, min_dpi=min_dpi, is_smask=False)
                if unwrapped_ascii:
                    res.bytes_before = orig_len
                    if res.decision == "skipped":
                        res.decision = "transformed"
                        res.reason = f"ascii-unwrapped ({res.reason})"
                return res

        return ObjectResult(
            object_id=obj_id,
            category="image",
            source_format="+".join(filters) if filters else "Unknown",
            target_codec="skip",
            decision="skipped",
            bytes_before=orig_len,
            bytes_after=len(stream.read_raw_bytes()),
            reason="no matching handler",
            min_dpi=min_dpi,
        )

