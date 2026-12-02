"""Stage 1 & Stage 6 structural purge (/PieceInfo, /Thumb, XMP) and /ObjStm + /XRef packing."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pikepdf

from surgipdf.config import CompressionConfig
from surgipdf.objects.ascii_filters import unwrap_all_ascii_streams
from surgipdf.telemetry import ObjectEvent


class StructureOptimizer:
    """Purges structural bloat in Stage 1 and packs /ObjStm + /XRef in Stage 6."""

    def __init__(self, config: CompressionConfig) -> None:
        self.config = config

    def purge(self, pdf: pikepdf.Pdf) -> list[ObjectEvent]:
        events: list[ObjectEvent] = []
        if not self.config.enable_structure_purge:
            return events

        # 1. Purge /PieceInfo across Root, Pages, Forms, and any indirect dicts
        if self.config.purge_piece_info:
            self._delete_key_everywhere(pdf, "/PieceInfo", "piece_info", events)

        # 2. Purge /Thumb on all Pages
        if self.config.purge_thumbnails:
            for idx, page in enumerate(pdf.pages):
                if "/Thumb" in page:
                    size = _estimate_obj_bytes(page["/Thumb"])
                    del page["/Thumb"]
                    events.append(
                        ObjectEvent(
                            object_id=f"page-{idx}-thumb",
                            category="structure",
                            source_format="Thumb",
                            target_codec="purged",
                            decision="purged",
                            bytes_before=size,
                            bytes_after=0,
                            reason="removed legacy page thumbnail",
                        )
                    )

        # 3. Purge bloated /Metadata XMP streams if enabled
        if self.config.purge_xmp_metadata:
            if "/Metadata" in pdf.Root:
                size = _estimate_obj_bytes(pdf.Root["/Metadata"])
                del pdf.Root["/Metadata"]
                events.append(
                    ObjectEvent(
                        object_id="root-metadata",
                        category="structure",
                        source_format="XMP",
                        target_codec="purged",
                        decision="purged",
                        bytes_before=size,
                        bytes_after=0,
                        reason="removed catalog XMP metadata stream",
                    )
                )
            for idx, page in enumerate(pdf.pages):
                if "/Metadata" in page:
                    size = _estimate_obj_bytes(page["/Metadata"])
                    del page["/Metadata"]
                    events.append(
                        ObjectEvent(
                            object_id=f"page-{idx}-metadata",
                            category="structure",
                            source_format="XMP",
                            target_codec="purged",
                            decision="purged",
                            bytes_before=size,
                            bytes_after=0,
                            reason="removed page XMP metadata stream",
                        )
                    )

        # 4. Strip ASCIIHexDecode & ASCII85Decode wrapper filters across all streams
        ascii_count, ascii_before, ascii_after = unwrap_all_ascii_streams(pdf)
        if ascii_count > 0:
            events.append(
                ObjectEvent(
                    object_id=f"ascii-wrappers-{ascii_count}",
                    category="structure",
                    source_format="ASCIIHex/ASCII85",
                    target_codec="unwrapped",
                    decision="transformed",
                    bytes_before=ascii_before,
                    bytes_after=ascii_after,
                    reason=f"unwrapped {ascii_count} 7-bit ASCII stream(s)",
                )
            )

        # 5. Clean unreferenced resources across pages
        try:
            pdf.remove_unreferenced_resources()
        except Exception:
            pass

        return events

    def _delete_key_everywhere(
        self,
        pdf: pikepdf.Pdf,
        key: str,
        label: str,
        events: list[ObjectEvent],
    ) -> None:
        if key in pdf.Root:
            size = _estimate_obj_bytes(pdf.Root[key])
            del pdf.Root[key]
            events.append(
                ObjectEvent(
                    object_id=f"root-{label}",
                    category="structure",
                    source_format=key.lstrip("/"),
                    target_codec="purged",
                    decision="purged",
                    bytes_before=size,
                    bytes_after=0,
                    reason=f"removed {key} from catalog",
                )
            )
        for obj in pdf.objects:
            if isinstance(obj, pikepdf.Dictionary) and key in obj:
                size = _estimate_obj_bytes(obj[key])
                del obj[key]
                og = obj.objgen
                events.append(
                    ObjectEvent(
                        object_id=f"{og[0]}:{og[1]}-{label}",
                        category="structure",
                        source_format=key.lstrip("/"),
                        target_codec="purged",
                        decision="purged",
                        bytes_before=size,
                        bytes_after=0,
                        reason=f"removed {key}",
                    )
                )

    def save_packed(self, pdf: pikepdf.Pdf, output_path: Path | str) -> None:
        """Stage 6 packaging: write PDF 1.5+ /ObjStm and compressed /XRef preserving Zopfli."""
        obj_mode = (
            pikepdf.ObjectStreamMode.generate
            if self.config.pack_object_streams
            else pikepdf.ObjectStreamMode.preserve
        )
        pdf.save(
            output_path,
            object_stream_mode=obj_mode,
            compress_streams=True,
            recompress_flate=False,
        )


def _estimate_obj_bytes(obj: Any) -> int:
    if isinstance(obj, pikepdf.Stream):
        try:
            return len(obj.read_raw_bytes())
        except Exception:
            return 0
    if isinstance(obj, pikepdf.Dictionary):
        total = 0
        for v in obj.values():
            if isinstance(v, pikepdf.Stream):
                total += _estimate_obj_bytes(v)
        return max(total, len(repr(obj)))
    return len(repr(obj))

