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


def _bucket_key(stream: pikepdf.Stream, kind: str) -> tuple[Any, ...]:
    """Cheap metadata key (no stream-byte read) used to skip hashing unique streams."""
    try:
        length = int(stream.get("/Length", -1))
    except Exception:
        length = -1
    if kind == "Image":
        return (
            "Image",
            length,
            int(stream.get("/Width", 0)),
            int(stream.get("/Height", 0)),
        )
    return ("Form", length)


class GlobalDeduplicator:
    """Deduplicates identical Image and Form XObjects across pages (bucketed before SHA-256)."""

    def __init__(self, config: CompressionConfig) -> None:
        self.config = config

    def deduplicate(self, pdf: pikepdf.Pdf) -> list[ObjectEvent]:
        events: list[ObjectEvent] = []
        if not self.config.enable_deduplication:
            return events

        # Bucket first-seen stream per (kind, /Length, /Width, /Height); hash only on collision
        bucket_first: dict[tuple[Any, ...], pikepdf.Stream] = {}
        bucket_hashed: set[tuple[Any, ...]] = set()
        canonical_by_fp: dict[tuple[str, str], pikepdf.Stream] = {}
        deduped_og: set[tuple[int, int]] = set()

        def _check_and_dedup(
            xobjs: pikepdf.Dictionary,
            key: Any,
            obj: pikepdf.Stream,
            kind: str,
        ) -> None:
            og = obj.objgen
            bkey = _bucket_key(obj, kind)
            first = bucket_first.get(bkey)
            if first is None:
                bucket_first[bkey] = obj
                return
            if first.objgen == og and bkey not in bucket_hashed:
                return

            if bkey not in bucket_hashed:
                bucket_hashed.add(bkey)
                first_fp = _stream_fingerprint(first)
                canonical_by_fp[(kind, first_fp)] = first

            fp = _stream_fingerprint(obj)
            canon = canonical_by_fp.get((kind, fp))
            if canon is not None and canon.objgen != og:
                xobjs[key] = canon
                if og not in deduped_og:
                    deduped_og.add(og)
                    source_fmt = "ImageXObject" if kind == "Image" else "FormXObject"
                    events.append(
                        ObjectEvent(
                            object_id=f"{og[0]}:{og[1]}",
                            category="deduplication",
                            source_format=source_fmt,
                            target_codec="deduplicated",
                            decision="deduplicated",
                            bytes_before=len(obj.read_raw_bytes()),
                            bytes_after=0,
                            reason=f"SHA-256 match with {canon.objgen}",
                        )
                    )
            else:
                canonical_by_fp[(kind, fp)] = obj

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
                    _check_and_dedup(xobjs, key, obj, "Image")
                elif subtype == pikepdf.Name.Form:
                    if og not in visited_forms:
                        visited_forms.add(og)
                        process_xobjects(obj.get("/Resources"), visited_forms)
                    _check_and_dedup(xobjs, key, obj, "Form")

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

