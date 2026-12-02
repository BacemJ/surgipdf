"""Base ObjectHandler interface, shared raster decoding/resampling, and strict rollback."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
import pikepdf
import pymupdf
from PIL import Image

from surgipdf.analyzers.image_classifier import (
    ClassificationResult,
    ImageBucket,
    ImageClassifier,
)
from surgipdf.codecs.base import CodecResult
from surgipdf.codecs.flate_indexed import FlateIndexedCodec
from surgipdf.codecs.future_codecs import BrotliCodec, JPEGXLCodec
from surgipdf.codecs.jbig2_codec import JBIG2Codec, binarize_grayscale
from surgipdf.codecs.jp2_codec import JP2Codec
from surgipdf.config import CompressionConfig


@dataclass
class ObjectContext:
    """Shared context passed to format-specific ObjectHandlers."""

    pdf: pikepdf.Pdf
    mupdf_doc: pymupdf.Document | None
    config: CompressionConfig
    classifier: ImageClassifier
    jbig2: JBIG2Codec
    jp2: JP2Codec
    flate_indexed: FlateIndexedCodec
    jxl: JPEGXLCodec | None = None
    brotli: BrotliCodec | None = None


@dataclass
class ObjectResult:
    """Outcome of processing a single PDF object."""

    object_id: str
    category: str
    source_format: str
    target_codec: str
    decision: str  # "skipped", "transformed", "rolled_back"
    bytes_before: int
    bytes_after: int
    reason: str = ""
    min_dpi: float | None = None
    downsampled: bool = False


def get_filter_chain(stream: pikepdf.Stream) -> list[str]:
    """Return ordered list of PDF filter names on a stream."""
    flt = stream.get("/Filter")
    if flt is None:
        return []
    if isinstance(flt, pikepdf.Array):
        return [str(x) for x in flt]
    return [str(flt)]


def is_ascii_wrapped(filters: list[str]) -> bool:
    """Return True if stream begins with ASCIIHexDecode or ASCII85Decode."""
    return bool(filters and filters[0] in ("/ASCIIHexDecode", "/ASCII85Decode"))


def compute_downsampled_shape(
    w: int, h: int, min_dpi: float | None, max_dpi: float
) -> tuple[int, int] | None:
    """Return (new_w, new_h) if min_dpi > max_dpi, else None."""
    if min_dpi is None or min_dpi <= max_dpi + 0.5 or w <= 1 or h <= 1:
        return None
    scale = max_dpi / min_dpi
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    if new_w >= w and new_h >= h:
        return None
    return new_w, new_h


def resample_pixels(
    pixels: np.ndarray,
    new_w: int,
    new_h: int,
    is_binary: bool = False,
) -> np.ndarray:
    """Downsample raster using area averaging (>=2x reduction) or Lanczos."""
    h, w = pixels.shape[:2]
    if w == new_w and h == new_h:
        return pixels

    ratio = max(w / new_w, h / new_h)
    if is_binary:
        # Area average then midpoint threshold preserves thin strokes cleanly
        gray_u8 = pixels.astype(np.uint8)
        resized = cv2.resize(gray_u8, (new_w, new_h), interpolation=cv2.INTER_AREA)
        return np.where(resized >= 128, 255, 0).astype(np.uint8)

    if ratio >= 2.0:
        return cv2.resize(pixels, (new_w, new_h), interpolation=cv2.INTER_AREA)

    mode = "L" if pixels.ndim == 2 else "RGB"
    im = Image.fromarray(pixels.astype(np.uint8), mode=mode)
    resized_im = im.resize((new_w, new_h), resample=Image.Resampling.LANCZOS)
    return np.array(resized_im, dtype=np.uint8)


def decode_image_stream(
    stream: pikepdf.Stream,
    mupdf_doc: pymupdf.Document | None,
) -> np.ndarray | None:
    """Decode any PDF Image XObject stream into uint8 (H, W) or (H, W, 3) array."""
    xref = stream.objgen[0]
    if mupdf_doc is not None and xref > 0:
        try:
            pix = pymupdf.Pixmap(mupdf_doc, xref)
            if pix.alpha and pix.n > 1:
                # Drop spurious alpha if present on base image
                pix = pymupdf.Pixmap(pix, 0)
            if pix.colorspace is not None and pix.colorspace.n not in (1, 3):
                pix = pymupdf.Pixmap(pymupdf.csRGB, pix)
            if pix.n == 1:
                return np.frombuffer(pix.samples, dtype=np.uint8).reshape(
                    pix.height, pix.width
                ).copy()
            if pix.n == 3:
                return np.frombuffer(pix.samples, dtype=np.uint8).reshape(
                    pix.height, pix.width, 3
                ).copy()
        except Exception:
            pass

    # Fallback via pikepdf.PdfImage for standalone / unlinked streams
    try:
        pimg = pikepdf.PdfImage(stream)
        pil_im = pimg.as_pil_image()
        if pil_im.mode == "1":
            return np.where(np.array(pil_im, dtype=np.uint8) > 0, 255, 0).astype(np.uint8)
        if pil_im.mode == "L":
            return np.array(pil_im, dtype=np.uint8)
        if pil_im.mode != "RGB":
            pil_im = pil_im.convert("RGB")
        return np.array(pil_im, dtype=np.uint8)
    except Exception:
        return None


def _build_pdf_colorspace(cs: Any) -> pikepdf.Object:
    if isinstance(cs, str):
        return pikepdf.Name(cs)
    if isinstance(cs, tuple) and len(cs) == 4 and cs[0] == "/Indexed":
        _, base_cs, hival, pal_bytes = cs
        return pikepdf.Array(
            [
                pikepdf.Name.Indexed,
                pikepdf.Name(base_cs),
                int(hival),
                pikepdf.String(pal_bytes),
            ]
        )
    raise ValueError(f"Unsupported colorspace spec: {cs!r}")


def apply_codec_result(
    stream: pikepdf.Stream,
    result: CodecResult,
    preserve_imagemask: bool = False,
) -> None:
    """Write encoded CodecResult bytes and PDF image dictionary entries onto stream."""
    stream.write(result.data, filter=pikepdf.Name(result.pdf_filter))
    stream["/Type"] = pikepdf.Name.XObject
    stream["/Subtype"] = pikepdf.Name.Image
    stream["/Width"] = int(result.width)
    stream["/Height"] = int(result.height)
    stream["/BitsPerComponent"] = int(result.bits_per_component)

    if preserve_imagemask:
        stream["/ImageMask"] = True
        if "/ColorSpace" in stream:
            del stream["/ColorSpace"]
    else:
        if "/ImageMask" in stream:
            del stream["/ImageMask"]
        stream["/ColorSpace"] = _build_pdf_colorspace(result.color_space)

    if result.decode_parms:
        dp = pikepdf.Dictionary()
        for k, v in result.decode_parms.items():
            key = k if k.startswith("/") else f"/{k}"
            dp[key] = v
        stream["/DecodeParms"] = dp
    elif "/DecodeParms" in stream:
        del stream["/DecodeParms"]

    if result.decode_array is not None:
        stream["/Decode"] = pikepdf.Array(result.decode_array)
    elif "/Decode" in stream:
        del stream["/Decode"]


def commit_with_rollback(
    stream: pikepdf.Stream,
    candidate: CodecResult,
    original_raw_len: int,
    force_downsample: bool,
    preserve_imagemask: bool = False,
) -> tuple[str, int, str]:
    """Enforce Invariant 2 (strict monotonic size rollback unless downsampled)."""
    new_len = len(candidate.data)
    if new_len < original_raw_len or force_downsample:
        apply_codec_result(stream, candidate, preserve_imagemask=preserve_imagemask)
        # Re-read actual stream raw length after pikepdf write
        written_len = len(stream.read_raw_bytes())
        return "transformed", written_len, candidate.notes or candidate.codec_name
    return (
        "rolled_back",
        original_raw_len,
        f"new={new_len} >= old={original_raw_len}",
    )


def route_and_encode(
    pixels: np.ndarray,
    ctx: ObjectContext,
    classification: ClassificationResult | None = None,
    min_dpi: float | None = None,
    is_smask: bool = False,
    is_imagemask: bool = False,
) -> CodecResult:
    """Route classified pixels to JBIG2, Indexed Flate, JPX, or future codecs."""
    if is_imagemask:
        gray = pixels if pixels.ndim == 2 else cv2.cvtColor(pixels, cv2.COLOR_RGB2GRAY)
        paint_mask = gray >= 128
        res = ctx.jbig2.encode(paint_mask, lossless=True)
        res.notes = "imagemask->jbig2"
        return res

    cls_res = classification or ctx.classifier.classify(
        pixels, is_smask=is_smask, min_dpi=min_dpi
    )

    if is_smask:
        gray = pixels if pixels.ndim == 2 else cv2.cvtColor(pixels, cv2.COLOR_RGB2GRAY)
        if cls_res.is_binary_alpha:
            # In PDF SMask: 0=transparent, 1=opaque. JBIG2 True->0, False->1.
            transparent_mask = gray < 128
            res = ctx.jbig2.encode(transparent_mask, lossless=True)
            res.notes = "smask-binary->jbig2"
            return res
        # Smooth gradient alpha: try JP2 vs Zopfli Flate, pick smaller
        jp2_res = _encode_continuous(gray, ctx)
        flate_res = ctx.flate_indexed.encode_lossless_direct(gray)
        chosen = jp2_res if len(jp2_res.data) < len(flate_res.data) else flate_res
        chosen.notes = f"smask-gradient->{chosen.codec_name}"
        return chosen

    if cls_res.bucket == ImageBucket.MONO_1BIT:
        gray = pixels if pixels.ndim == 2 else cv2.cvtColor(pixels, cv2.COLOR_RGB2GRAY)
        is_black = binarize_grayscale(gray)
        res = ctx.jbig2.encode(is_black, lossless=True)
        res.notes = f"MONO_1BIT ({cls_res.reason})"
        return res

    if cls_res.bucket == ImageBucket.INDEXED_LOW_BIT:
        res = ctx.flate_indexed.encode(
            pixels, palette=cls_res.palette, indices=cls_res.indices
        )
        res.notes = f"INDEXED_LOW_BIT ({cls_res.reason})"
        return res

    # CONTINUOUS_TONE (or high-color flat UI):
    # If very flat synthetic UI (>90% zero-gradient) with >256 colors, compare lossless Flate vs high-PSNR JPX
    h, w = pixels.shape[:2]
    if min(w, h) < 8:
        return ctx.flate_indexed.encode_lossless_direct(pixels)

    if cls_res.flat_ratio >= ctx.config.flat_gradient_ratio:
        flate_res = ctx.flate_indexed.encode_lossless_direct(pixels)
        lossy_res = _encode_continuous(
            pixels, ctx, target_psnr=max(ctx.config.target_psnr_db, 45.0)
        )
        chosen = flate_res if len(flate_res.data) <= len(lossy_res.data) * 1.15 else lossy_res
        chosen.notes = f"flat-ui->{chosen.codec_name}"
        return chosen

    res = _encode_continuous(pixels, ctx)
    res.notes = f"CONTINUOUS_TONE->{res.codec_name}"
    return res


def _encode_continuous(
    pixels: np.ndarray,
    ctx: ObjectContext,
    target_psnr: float | None = None,
) -> CodecResult:
    if ctx.config.use_future_jxl and ctx.jxl is not None and ctx.jxl.is_available():
        return ctx.jxl.encode(pixels)
    return ctx.jp2.encode(pixels, target_psnr_db=target_psnr)


class ObjectHandler(ABC):
    """Abstract base class for original-format PDF stream handlers."""

    format_name: str = "base"

    @abstractmethod
    def can_handle(self, stream: pikepdf.Stream, filters: list[str]) -> bool:
        """Return True if this handler owns the stream's original PDF filter."""

    @abstractmethod
    def process(
        self,
        stream: pikepdf.Stream,
        ctx: ObjectContext,
        min_dpi: float | None = None,
        is_smask: bool = False,
    ) -> ObjectResult:
        """Inspect, optionally transform, and apply strict rollback to stream."""


def process_decoded_raster(
    stream: pikepdf.Stream,
    ctx: ObjectContext,
    source_format: str,
    min_dpi: float | None = None,
    is_smask: bool = False,
    force_binary: bool = False,
) -> ObjectResult:
    """Shared pipeline for legacy/decoded rasters (CCITT, LZW, RLE, SMask)."""
    obj_id = f"{stream.objgen[0]}:{stream.objgen[1]}"
    raw_len = len(stream.read_raw_bytes())
    w = int(stream.get("/Width", 0))
    h = int(stream.get("/Height", 0))
    new_shape = compute_downsampled_shape(w, h, min_dpi, ctx.config.max_dpi)
    needs_downsample = new_shape is not None

    pixels = decode_image_stream(stream, ctx.mupdf_doc)
    if pixels is None:
        return ObjectResult(
            object_id=obj_id,
            category="smask" if is_smask else "image",
            source_format=source_format,
            target_codec="skip",
            decision="skipped",
            bytes_before=raw_len,
            bytes_after=raw_len,
            reason="decode failed",
            min_dpi=min_dpi,
        )

    is_imagemask = bool(stream.get("/ImageMask", False))
    cls_res = ctx.classifier.classify(pixels, is_smask=is_smask, min_dpi=min_dpi)
    work_pixels = pixels
    if needs_downsample and new_shape is not None:
        is_bin = force_binary or is_imagemask or (cls_res.bucket == ImageBucket.MONO_1BIT)
        work_pixels = resample_pixels(pixels, new_shape[0], new_shape[1], is_binary=is_bin)
        cls_res = ctx.classifier.classify(
            work_pixels, is_smask=is_smask, min_dpi=ctx.config.max_dpi
        )

    if force_binary and not is_smask and not is_imagemask:
        cls_res = ClassificationResult(
            bucket=ImageBucket.MONO_1BIT,
            is_grayscale=True,
            mono_ratio=1.0,
            reason="1-bit fax/binary source",
        )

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
        source_format=source_format,
        target_codec=candidate.codec_name if decision == "transformed" else source_format,
        decision=decision,
        bytes_before=raw_len,
        bytes_after=after_len,
        reason=reason,
        min_dpi=min_dpi,
        downsampled=needs_downsample and decision == "transformed",
    )
