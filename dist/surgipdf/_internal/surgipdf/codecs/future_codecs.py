"""Future-ready codec adapters for JPEG XL (JXLDecode) and Brotli (BrotliDecode)."""

from __future__ import annotations

import io
import importlib.util

import numpy as np
from PIL import Image

from surgipdf.codecs.base import CodecAdapter, CodecResult


class JPEGXLCodec(CodecAdapter):
    """Drop-in JPEG XL adapter producing /JXLDecode streams (future PDF standard)."""

    name = "jxl"
    pdf_filter = "/JXLDecode"
    is_future_standard = True

    def __init__(self, quality: int = 92, lossless: bool = False) -> None:
        self.quality = quality
        self.lossless = lossless

    @classmethod
    def is_available(cls) -> bool:
        if importlib.util.find_spec("pillow_jxl") is None:
            return False
        try:
            import pillow_jxl  # noqa: F401
        except Exception:
            return False
        return "JXL" in Image.SAVE

    def encode(self, pixels: np.ndarray, lossless: bool | None = None) -> CodecResult:
        if not self.is_available():
            raise RuntimeError("pillow-jxl-plugin is not available in this environment")
        import pillow_jxl  # noqa: F401

        if pixels.ndim == 3 and pixels.shape[2] == 1:
            pixels = pixels[:, :, 0]
        if pixels.ndim == 2:
            mode = "L"
            cs = "/DeviceGray"
        elif pixels.ndim == 3 and pixels.shape[2] == 3:
            mode = "RGB"
            cs = "/DeviceRGB"
        else:
            raise ValueError(f"Unsupported image shape for JPEGXLCodec: {pixels.shape}")

        h, w = pixels.shape[:2]
        use_lossless = self.lossless if lossless is None else lossless
        im = Image.fromarray(pixels.astype(np.uint8), mode=mode)
        buf = io.BytesIO()
        if use_lossless:
            im.save(buf, format="JXL", lossless=True)
        else:
            im.save(buf, format="JXL", quality=self.quality)
        return CodecResult(
            data=buf.getvalue(),
            pdf_filter=self.pdf_filter,
            bits_per_component=8,
            color_space=cs,
            width=w,
            height=h,
            lossless=use_lossless,
            codec_name="jxl-future",
            notes="future-codec-experimental",
        )


class BrotliCodec(CodecAdapter):
    """Drop-in Brotli adapter producing /BrotliDecode streams (future PDF standard)."""

    name = "brotli"
    pdf_filter = "/BrotliDecode"
    is_future_standard = True

    def __init__(self, quality: int = 11) -> None:
        self.quality = quality

    @classmethod
    def is_available(cls) -> bool:
        return importlib.util.find_spec("brotli") is not None

    def encode(
        self,
        raw_bytes: bytes,
        width: int = 0,
        height: int = 0,
        bits_per_component: int = 8,
        color_space: str = "/DeviceRGB",
    ) -> CodecResult:
        import brotli

        compressed = brotli.compress(raw_bytes, quality=self.quality)
        return CodecResult(
            data=compressed,
            pdf_filter=self.pdf_filter,
            bits_per_component=bits_per_component,
            color_space=color_space,
            width=width,
            height=height,
            lossless=True,
            codec_name="brotli-future",
            notes="future-codec-experimental",
        )

