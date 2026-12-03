"""1/2/4/8-bit Indexed bit-packer + vectorized PNG predictors + Zopfli Flate encoder."""

from __future__ import annotations

import zlib

import numpy as np
import zopfli.zlib

from surgipdf.codecs.base import CodecAdapter, CodecResult


def zopfli_compress(
    data: bytes, iterations: int = 15, blocksplitting: bool = True
) -> bytes:
    """Compress raw bytes into a zlib-wrapped Flate stream using Zopfli."""
    return zopfli.zlib.compress(
        data,
        numiterations=iterations,
        blocksplitting=1 if blocksplitting else 0,
    )


def pack_indices_rows(indices_2d: np.ndarray, bpc: int) -> np.ndarray:
    """Pack (H, W) uint8 index matrix into (H, row_bytes) MSB-first byte rows."""
    h, w = indices_2d.shape
    if bpc == 8:
        return np.ascontiguousarray(indices_2d, dtype=np.uint8)
    if bpc not in (1, 2, 4):
        raise ValueError(f"Unsupported BitsPerComponent for packing: {bpc}")
    ppb = 8 // bpc
    pad = (-w) % ppb
    arr = indices_2d
    if pad:
        arr = np.pad(arr, ((0, 0), (0, pad)), mode="constant", constant_values=0)
    arr = arr.reshape(h, -1, ppb).astype(np.uint8)
    shifts = np.arange(ppb - 1, -1, -1, dtype=np.uint8) * bpc
    packed = np.bitwise_or.reduce(arr << shifts, axis=2)
    return np.ascontiguousarray(packed, dtype=np.uint8)


def apply_png_predictor_15(rows: np.ndarray, bpp: int = 1) -> bytes:
    """Apply optimal per-row PNG predictors (Predictor 15) vectorized across all rows."""
    h, n = rows.shape
    if h == 0 or n == 0:
        return b""
    cur = rows.astype(np.int16)
    left = np.zeros_like(cur)
    if n > bpp:
        left[:, bpp:] = cur[:, :-bpp]
    up = np.zeros_like(cur)
    if h > 1:
        up[1:] = cur[:-1]
    upleft = np.zeros_like(cur)
    if h > 1 and n > bpp:
        upleft[1:, bpp:] = cur[:-1, :-bpp]

    f0 = cur & 0xFF
    f1 = (cur - left) & 0xFF
    f2 = (cur - up) & 0xFF
    f3 = (cur - ((left + up) >> 1)) & 0xFF

    p = left + up - upleft
    pa = np.abs(p - left)
    pb = np.abs(p - up)
    pc = np.abs(p - upleft)
    pr = np.where((pa <= pb) & (pa <= pc), left, np.where(pb <= pc, up, upleft))
    f4 = (cur - pr) & 0xFF

    candidates = (f0, f1, f2, f3, f4)
    scores = np.stack(
        [np.sum(np.minimum(f, 256 - f), axis=1) for f in candidates],
        axis=0,
    )
    best_idx = np.argmin(scores, axis=0)  # shape (H,)

    # Gather winning row for each scanline
    stacked = np.stack(candidates, axis=0)  # (5, H, n)
    best_rows = stacked[best_idx, np.arange(h)].astype(np.uint8)
    out = np.empty((h, n + 1), dtype=np.uint8)
    out[:, 0] = best_idx.astype(np.uint8)
    out[:, 1:] = best_rows
    return out.tobytes()


class FlateIndexedCodec(CodecAdapter):
    """Exact 1/2/4/8-bit /Indexed palette packer + PNG Predictor 15 + Zopfli encoder."""

    name = "flate-indexed"
    pdf_filter = "/FlateDecode"

    def __init__(self, zopfli_iterations: int = 15) -> None:
        self.zopfli_iterations = zopfli_iterations

    @classmethod
    def is_available(cls) -> bool:
        return True

    def encode(
        self,
        pixels: np.ndarray,
        palette: np.ndarray | None = None,
        indices: np.ndarray | None = None,
    ) -> CodecResult:
        """Encode exact <=256 color image into minimal 1/2/4/8-bit /Indexed FlateDecode."""
        if palette is None or indices is None:
            palette, indices = extract_palette(pixels)

        n_colors = int(palette.shape[0])
        if n_colors == 0 or n_colors > 256:
            raise ValueError(f"Palette size must be 1..256, got {n_colors}")

        h, w = indices.shape
        if n_colors <= 2:
            bpc = 1
        elif n_colors <= 4:
            bpc = 2
        elif n_colors <= 16:
            bpc = 4
        else:
            bpc = 8

        # Use compact /DeviceGray base when every palette entry is pure gray
        if palette.ndim == 2 and palette.shape[1] == 3:
            is_gray_palette = bool(
                np.all(palette[:, 0] == palette[:, 1])
                and np.all(palette[:, 1] == palette[:, 2])
            )
            if is_gray_palette:
                base_cs = "/DeviceGray"
                pal_bytes = palette[:, 0].astype(np.uint8).tobytes()
            else:
                base_cs = "/DeviceRGB"
                pal_bytes = palette.astype(np.uint8).tobytes()
        elif palette.ndim == 1:
            base_cs = "/DeviceGray"
            pal_bytes = palette.astype(np.uint8).tobytes()
        else:
            raise ValueError(f"Unexpected palette shape: {palette.shape}")

        rows = pack_indices_rows(indices, bpc)
        raw_bytes = rows.tobytes()
        pred_bytes = apply_png_predictor_15(rows, bpp=1)

        # Pick raw vs predictor via fast zlib-9 check, then compress winner once
        use_pred = len(zlib.compress(pred_bytes, 9)) < len(zlib.compress(raw_bytes, 9))
        winner = pred_bytes if use_pred else raw_bytes
        if len(winner) > 120_000:
            chosen = zopfli_compress(winner, iterations=min(self.zopfli_iterations, 3), blocksplitting=False)
        else:
            chosen = zopfli_compress(winner, iterations=self.zopfli_iterations)
        decode_parms = (
            {
                "Predictor": 15,
                "Colors": 1,
                "BitsPerComponent": bpc,
                "Columns": w,
            }
            if use_pred
            else None
        )

        return CodecResult(
            data=chosen,
            pdf_filter=self.pdf_filter,
            bits_per_component=bpc,
            color_space=("/Indexed", base_cs, n_colors - 1, pal_bytes),
            width=w,
            height=h,
            decode_parms=decode_parms,
            lossless=True,
            codec_name=f"flate-indexed-{bpc}bit",
        )

    def encode_gray_levels(self, levels: np.ndarray, bpc: int) -> CodecResult:
        """Pack integer gray levels (0 .. 2**bpc-1) as a /DeviceGray 1/2/4/8-bit Flate image.

        Used for soft-mask coverage planes: a sparse plane (mostly 0 with thin anti-aliased edges)
        compresses to a fraction of an 8-bit plane at the same visual accuracy.
        """
        h, w = levels.shape
        rows = pack_indices_rows(levels.astype(np.uint8), bpc)
        raw_bytes = rows.tobytes()
        pred_bytes = apply_png_predictor_15(rows, bpp=1)
        # Pick raw vs predictor with a cheap zlib-9 estimate, then run Zopfli ONCE on the winner
        # (Zopfli on both variants cost ~2x; >5 iterations gains <0.5% on sparse planes).
        use_pred = len(zlib.compress(pred_bytes, 9)) < len(zlib.compress(raw_bytes, 9))
        winner = pred_bytes if use_pred else raw_bytes
        if len(winner) > 200_000:
            # Sparse/large alpha planes (>200 KB) incur multi-second O(N^2) Zopfli blocksplitting
            data = zlib.compress(winner, 9)
        elif len(winner) > 64_000:
            data = zopfli_compress(winner, iterations=min(self.zopfli_iterations, 3), blocksplitting=False)
        else:
            data = zopfli_compress(winner, iterations=min(self.zopfli_iterations, 8))
        decode_parms = (
            {
                "Predictor": 15,
                "Colors": 1,
                "BitsPerComponent": bpc,
                "Columns": w,
            }
            if use_pred
            else None
        )
        return CodecResult(
            data=data,
            pdf_filter=self.pdf_filter,
            bits_per_component=bpc,
            color_space="/DeviceGray",
            width=w,
            height=h,
            decode_parms=decode_parms,
            lossless=True,
            codec_name=f"flate-gray-{bpc}bit",
        )

    def encode_lossless_direct(self, pixels: np.ndarray) -> CodecResult:
        """Encode 8-bit Gray or RGB losslessly with PNG Predictor 15 + Zopfli."""
        if pixels.ndim == 3 and pixels.shape[2] == 1:
            pixels = pixels[:, :, 0]
        h, w = pixels.shape[:2]
        if pixels.ndim == 2:
            colors = 1
            cs = "/DeviceGray"
            rows = np.ascontiguousarray(pixels, dtype=np.uint8)
        elif pixels.ndim == 3 and pixels.shape[2] == 3:
            colors = 3
            cs = "/DeviceRGB"
            rows = np.ascontiguousarray(pixels.reshape(h, w * 3), dtype=np.uint8)
        else:
            raise ValueError(f"Unsupported shape for direct Flate: {pixels.shape}")

        raw_bytes = rows.tobytes()
        pred_bytes = apply_png_predictor_15(rows, bpp=colors)
        use_pred = len(zlib.compress(pred_bytes, 9)) < len(zlib.compress(raw_bytes, 9))

        if use_pred:
            chosen = zopfli_compress(pred_bytes, iterations=self.zopfli_iterations)
            decode_parms = {
                "Predictor": 15,
                "Colors": colors,
                "BitsPerComponent": 8,
                "Columns": w,
            }
        else:
            chosen = zopfli_compress(raw_bytes, iterations=self.zopfli_iterations)
            decode_parms = None

        return CodecResult(
            data=chosen,
            pdf_filter=self.pdf_filter,
            bits_per_component=8,
            color_space=cs,
            width=w,
            height=h,
            decode_parms=decode_parms,
            lossless=True,
            codec_name="flate-zopfli",
        )


def extract_palette(pixels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Extract unique palette and 2D uint8 index array for images with <= 256 colors."""
    if pixels.ndim == 3 and pixels.shape[2] == 1:
        pixels = pixels[:, :, 0]
    h, w = pixels.shape[:2]
    if pixels.ndim == 2:
        uniq, inv = np.unique(pixels.ravel(), return_inverse=True)
        return uniq.astype(np.uint8), inv.reshape(h, w).astype(np.uint8)

    flat = pixels.reshape(-1, 3).astype(np.uint32)
    packed = flat[:, 0] | (flat[:, 1] << 8) | (flat[:, 2] << 16)
    uniq, inv = np.unique(packed, return_inverse=True)
    palette = np.stack(
        [uniq & 0xFF, (uniq >> 8) & 0xFF, (uniq >> 16) & 0xFF], axis=1
    ).astype(np.uint8)
    return palette, inv.reshape(h, w).astype(np.uint8)

