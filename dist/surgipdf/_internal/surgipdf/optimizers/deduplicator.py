"""Stage 2 global SHA-256 deduplication for Image, Form, and Font streams."""

from __future__ import annotations

import hashlib
from typing import Any

import pikepdf

from surgipdf.config import CompressionConfig
from surgipdf.telemetry import ObjectEvent


def _stream_fingerprint(stream: pikepdf.Stream) -> str:
    """Compute SHA-256 fingerprint over stream bytes + rendering-critical dict entries."""
    h = hashlib.sha256()
    raw = stream.read_raw_bytes()
    h.update(len(raw).to_bytes(8, "big"))
    h.update(raw)

    subtype = str(stream.get("/Subtype", ""))
    h.update(subtype.encode("utf-8"))

    # Include metadata that alters visual interpretation of identical raw bytes
    for key in (
        "/Width",
        "/Height",
        "/BitsPerComponent",
        "/ImageMask",
        "/Filter",
        "/DecodeParms",
        "/Decode",
        "/ColorSpace",
        "/BBox",
        "/Matrix",
        "/Interpolate",
    ):
        if key in stream:
            h.update(key.encode("utf-8"))
            h.update(_canonical_obj_repr(stream[key]).encode("utf-8"))
    if "/SMask" in stream and isinstance(stream["/SMask"], pikepdf.Stream):
        sm = stream["/SMask"]
        h.update(b"/SMask")
        h.update(hashlib.sha256(sm.read_raw_bytes()).digest())
    return h.hexdigest()


def _canonical_obj_repr(obj: Any, depth: int = 0) -> str:
    if depth > 4:
        return "..."
    if isinstance(obj, pikepdf.Stream):
        return f"Stream({hashlib.sha256(obj.read_raw_bytes()).hexdigest()})"
    if isinstance(obj, pikepdf.Array):
        return "[" + ",".join(_canonical_obj_repr(x, depth + 1) for x in obj) + "]"
    if isinstance(obj, pikepdf.Dictionary):
        items = sorted(str(k) for k in obj.keys())
        return "{" + ",".join(f"{k}:{_canonical_obj_repr(obj[k], depth + 1)}" for k in items) + "}"
    if isinstance(obj, pikepdf.String):
        return f"Bytes({hashlib.sha256(bytes(obj)).hexdigest()})"
    return str(obj)


class GlobalDeduplicator:
    """Deduplicates identical Image and Form XObjects across pages by SHA-256."""

    def __init__(self, config: CompressionConfig) -> None:
        self.config = config

    def deduplicate(self, pdf: pikepdf.Pdf) -> list[ObjectEvent]:
        events: list[ObjectEvent] = []
        if not self.config.enable_deduplication:
            return events

        canonical_images: dict[str, pikepdf.Stream] = {}
        canonical_forms: dict[str, pikepdf.Stream] = {}
        deduped_og: set[tuple[int, int]] = set()

        def process_xobjects(res: Any, visited_forms: set[tuple[int, int]]) -> None:
            if not isinstance(res, pikepdf.Dictionary):
                return
            xobjs = res.get("/XObject")
            if not isinstance(xobjs, pikepdf.Dictionary):
                return

            for key in list(xobjs.keys()):
                obj = xobjs.get(key)
                if not isinstance(obj, pikepdf.Stream):
                    continue
                og = obj.objgen
                subtype = obj.get("/Subtype")

                if subtype == pikepdf.Name.Image:
                    fp = _stream_fingerprint(obj)
                    if fp in canonical_images and canonical_images[fp].objgen != og:
                        xobjs[key] = canonical_images[fp]
                        if og not in deduped_og:
                            deduped_og.add(og)
                            events.append(
                                ObjectEvent(
                                    object_id=f"{og[0]}:{og[1]}",
                                    category="deduplication",
                                    source_format="ImageXObject",
                                    target_codec="deduplicated",
                                    decision="deduplicated",
                                    bytes_before=len(obj.read_raw_bytes()),
                                    bytes_after=0,
                                    reason=f"SHA-256 match with {canonical_images[fp].objgen}",
                                )
                            )
                    else:
                        canonical_images[fp] = obj

                elif subtype == pikepdf.Name.Form:
                    if og not in visited_forms:
                        visited_forms.add(og)
                        process_xobjects(obj.get("/Resources"), visited_forms)
                    fp = _stream_fingerprint(obj)
                    if fp in canonical_forms and canonical_forms[fp].objgen != og:
                        xobjs[key] = canonical_forms[fp]
                        if og not in deduped_og:
                            deduped_og.add(og)
                            events.append(
                                ObjectEvent(
                                    object_id=f"{og[0]}:{og[1]}",
                                    category="deduplication",
                                    source_format="FormXObject",
                                    target_codec="deduplicated",
                                    decision="deduplicated",
                                    bytes_before=len(obj.read_raw_bytes()),
                                    bytes_after=0,
                                    reason=f"SHA-256 match with {canonical_forms[fp].objgen}",
                                )
                            )
                    else:
                        canonical_forms[fp] = obj

        visited_forms: set[tuple[int, int]] = set()
        for page in pdf.pages:
            process_xobjects(page.get("/Resources"), visited_forms)
            annots = page.get("/Annots")
            if isinstance(annots, pikepdf.Array):
                for annot in annots:
                    if isinstance(annot, pikepdf.Dictionary):
                        ap = annot.get("/AP")
                        if isinstance(ap, pikepdf.Dictionary):
                            for k in ("/N", "/R", "/D"):
                                entry = ap.get(k)
                                if isinstance(entry, pikepdf.Stream):
                                    process_xobjects(entry.get("/Resources"), visited_forms)

        return events

