"""/ICCBased stream optimizer: SHA-256 deduplication and compact sRGB replacement."""

from __future__ import annotations

import functools
import hashlib
import io

import pikepdf
from PIL import ImageCms

from surgipdf.codecs.flate_indexed import zopfli_compress
from surgipdf.config import CompressionConfig
from surgipdf.telemetry import ObjectEvent


def _build_compact_srgb_bytes() -> bytes:
    prof = ImageCms.createProfile("sRGB")
    return ImageCms.ImageCmsProfile(prof).tobytes()


_COMPACT_SRGB_RAW = _build_compact_srgb_bytes()


def is_standard_srgb_profile(raw_icc: bytes) -> bool:
    """Detect whether raw ICC profile bytes represent a standard sRGB color profile."""
    if len(raw_icc) < 128:
        return False
    # Header color space bytes [16:20] must be RGB, PCS [20:24] must be XYZ
    if raw_icc[16:20] != b"RGB " or raw_icc[20:24] != b"XYZ ":
        return False
    try:
        prof = ImageCms.ImageCmsProfile(io.BytesIO(raw_icc))
        desc = (ImageCms.getProfileDescription(prof) or "").lower()
        name = (ImageCms.getProfileName(prof) or "").lower()
        text = f"{desc} {name}"
    except Exception:
        text = raw_icc[:4096].decode("latin1", errors="ignore").lower()

    if "srgb" not in text:
        return False
    # Never replace wide-gamut, linear, or scRGB variants with standard sRGB
    exclusions = ("linear", "scrgb", "adobe", "p3", "rec2020", "prophoto", "romm")
    return not any(tok in text for tok in exclusions)


@functools.lru_cache(maxsize=4)
def _get_compact_srgb_zopfli(iterations: int) -> bytes:
    return zopfli_compress(_COMPACT_SRGB_RAW, iterations=iterations)


class ICCProfileOptimizer:
    """Optimizes /ICCBased streams via compact sRGB replacement and SHA-256 deduplication."""

    def __init__(self, config: CompressionConfig) -> None:
        self.config = config

    def optimize(self, pdf: pikepdf.Pdf) -> list[ObjectEvent]:
        events: list[ObjectEvent] = []
        if not self.config.enable_icc_optimization:
            return events

        seen_streams: set[tuple[int, int]] = set()
        canonical_by_sha: dict[str, pikepdf.Stream] = {}

        # Walk all /ICCBased arrays in the PDF
        icc_arrays: list[pikepdf.Array] = []
        for obj in pdf.objects:
            if (
                isinstance(obj, pikepdf.Array)
                and len(obj) >= 2
                and obj[0] == pikepdf.Name.ICCBased
                and isinstance(obj[1], pikepdf.Stream)
            ):
                icc_arrays.append(obj)

        for arr in icc_arrays:
            icc_stream = arr[1]
            og = icc_stream.objgen
            obj_id = f"{og[0]}:{og[1]}"

            # Deduplicate identical ICC profile streams across the document
            try:
                raw_icc = icc_stream.read_bytes()
            except Exception:
                continue

            raw_stream_len = len(icc_stream.read_raw_bytes())
            n_components = int(icc_stream.get("/N", 3))

            if (
                og not in seen_streams
                and n_components == 3
                and raw_stream_len > self.config.icc_bloat_threshold_bytes
                and is_standard_srgb_profile(raw_icc)
            ):
                compact_srgb_z = _get_compact_srgb_zopfli(self.config.zopfli_iterations)
                if len(compact_srgb_z) < raw_stream_len:
                    icc_stream.write(
                        compact_srgb_z, filter=pikepdf.Name.FlateDecode
                    )
                    new_len = len(icc_stream.read_raw_bytes())
                    raw_icc = _COMPACT_SRGB_RAW
                    events.append(
                        ObjectEvent(
                            object_id=obj_id,
                            category="icc_profile",
                            source_format="ICCBased",
                            target_codec="compact-srgb-zopfli",
                            decision="transformed",
                            bytes_before=raw_stream_len,
                            bytes_after=new_len,
                            reason="replaced bloated standard sRGB profile",
                        )
                    )
                    raw_stream_len = new_len

            sha = hashlib.sha256(raw_icc).hexdigest()
            if sha in canonical_by_sha and canonical_by_sha[sha].objgen != og:
                arr[1] = canonical_by_sha[sha]
                if og not in seen_streams:
                    seen_streams.add(og)
                    events.append(
                        ObjectEvent(
                            object_id=obj_id,
                            category="icc_profile",
                            source_format="ICCBased",
                            target_codec="deduplicated",
                            decision="deduplicated",
                            bytes_before=raw_stream_len,
                            bytes_after=0,
                            reason=f"SHA-256 match with {canonical_by_sha[sha].objgen}",
                        )
                    )
            else:
                canonical_by_sha[sha] = icc_stream
                if og not in seen_streams:
                    seen_streams.add(og)
                    # Try Zopfli recompression on non-sRGB ICC profiles under strict rollback
                    if len(raw_icc) > 0:
                        z_icc = zopfli_compress(
                            raw_icc, iterations=self.config.zopfli_iterations
                        )
                        if len(z_icc) < raw_stream_len:
                            icc_stream.write(z_icc, filter=pikepdf.Name.FlateDecode)
                            new_len = len(icc_stream.read_raw_bytes())
                            events.append(
                                ObjectEvent(
                                    object_id=obj_id,
                                    category="icc_profile",
                                    source_format="ICCBased",
                                    target_codec="zopfli",
                                    decision="transformed",
                                    bytes_before=raw_stream_len,
                                    bytes_after=new_len,
                                    reason="recompressed ICC profile with Zopfli",
                                )
                            )
                        else:
                            events.append(
                                ObjectEvent(
                                    object_id=obj_id,
                                    category="icc_profile",
                                    source_format="ICCBased",
                                    target_codec="skip",
                                    decision="skipped",
                                    bytes_before=raw_stream_len,
                                    bytes_after=raw_stream_len,
                                    reason="already compact ICC profile",
                                )
                            )

        return events

