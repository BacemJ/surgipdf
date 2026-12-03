"""Pixel histogram, gradient entropy, and disguised-monochrome raster classifier."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import cv2
import numpy as np

from surgipdf.config import CompressionConfig


class ImageBucket(str, Enum):
    """Five content-aware compression buckets from Stage 5 Step 3."""

    MONO_1BIT = "MONO_1BIT"
    INDEXED_LOW_BIT = "INDEXED_LOW_BIT"
    ALPHA_MASK = "ALPHA_MASK"
    MIXED_PAGE_MRC = "MIXED_PAGE_MRC"
    CONTINUOUS_TONE = "CONTINUOUS_TONE"


@dataclass
class ClassificationResult:
    """Result returned by ImageClassifier."""

    bucket: ImageBucket
    is_grayscale: bool
    unique_colors: int | None = None
    flat_ratio: float = 0.0
    mono_ratio: float = 0.0
    is_binary_alpha: bool = False
    palette: np.ndarray | None = None
    indices: np.ndarray | None = None
    reason: str = ""


class ImageClassifier:
    """Classifies decoded raster arrays by true pixel content, not PDF header."""

    def __init__(self, config: CompressionConfig) -> None:
        self.config = config

    def classify(
        self,
        pixels: np.ndarray,
        is_smask: bool = False,
        min_dpi: float | None = None,
    ) -> ClassificationResult:
        """Classify a uint8 (H, W) or (H, W, 3) raster array."""
        if pixels.ndim == 3 and pixels.shape[2] == 1:
            pixels = pixels[:, :, 0]

        if is_smask:
            return self._classify_smask(pixels)

        is_gray, gray = self._check_grayscale(pixels)
        if is_gray:
            mono_ratio = self._compute_mono_ratio(gray)
            if mono_ratio >= self.config.mono_extreme_ratio:
                return ClassificationResult(
                    bucket=ImageBucket.MONO_1BIT,
                    is_grayscale=True,
                    mono_ratio=mono_ratio,
                    reason=f"monochrome extreme ratio={mono_ratio:.4f}",
                )
            if self._is_antialiased_monochrome_scan(gray):
                relaxed_ratio = float(np.mean((gray < 45) | (gray > 210)))
                return ClassificationResult(
                    bucket=ImageBucket.MONO_1BIT,
                    is_grayscale=True,
                    mono_ratio=relaxed_ratio,
                    reason=f"edge-ringed/anti-aliased 1-bit scan (ratio={relaxed_ratio:.4f})",
                )

        # Check exact unique colors <= 256 (fast-exit on prefix slice for photos)
        target_arr = gray if is_gray else pixels
        unique_cnt, palette, indices = self._count_unique_up_to_256(target_arr)
        flat_ratio = self._compute_flat_ratio(gray)

        # Note: uint8 grayscale always has <=256 values; require low color count or flat UI structure
        is_valid_indexed = unique_cnt is not None and unique_cnt <= 256 and (
            not is_gray or unique_cnt <= 16 or flat_ratio >= 0.70
        )
        if is_valid_indexed:
            return ClassificationResult(
                bucket=ImageBucket.INDEXED_LOW_BIT,
                is_grayscale=is_gray,
                unique_colors=unique_cnt,
                flat_ratio=flat_ratio,
                palette=palette,
                indices=indices,
                reason=f"exact unique_colors={unique_cnt}",
            )

        # Optional MRC check for full-page mixed text+photo scans
        h, w = pixels.shape[:2]
        if (
            self.config.enable_mrc
            and (min_dpi is None or min_dpi >= self.config.mrc_min_dpi)
            and min(h, w) >= 256
            and self._looks_like_mixed_mrc(gray)
        ):
            return ClassificationResult(
                bucket=ImageBucket.MIXED_PAGE_MRC,
                is_grayscale=is_gray,
                flat_ratio=flat_ratio,
                reason="mixed high-contrast strokes and continuous-tone regions",
            )

        return ClassificationResult(
            bucket=ImageBucket.CONTINUOUS_TONE,
            is_grayscale=is_gray,
            flat_ratio=flat_ratio,
            reason="continuous-tone raster (>256 colors)",
        )

    def _classify_smask(self, pixels: np.ndarray) -> ClassificationResult:
        if pixels.ndim == 3:
            gray = cv2.cvtColor(pixels, cv2.COLOR_RGB2GRAY)
        else:
            gray = pixels
        extreme = np.mean((gray < 10) | (gray > 245))
        is_binary = bool(extreme >= self.config.mono_extreme_ratio)
        return ClassificationResult(
            bucket=ImageBucket.ALPHA_MASK,
            is_grayscale=True,
            mono_ratio=float(extreme),
            is_binary_alpha=is_binary,
            reason=f"smask {'binary' if is_binary else 'gradient'} (extreme={extreme:.4f})",
        )

    def _check_grayscale(self, pixels: np.ndarray) -> tuple[bool, np.ndarray]:
        if pixels.ndim == 2:
            return True, pixels
        tol = self.config.mono_channel_tol
        r = pixels[:, :, 0].astype(np.int16)
        g = pixels[:, :, 1].astype(np.int16)
        b = pixels[:, :, 2].astype(np.int16)
        is_gray = bool(np.all(np.abs(r - g) <= tol) and np.all(np.abs(g - b) <= tol))
        if is_gray:
            # Exact channel if identical, else luminance/green proxy
            if np.array_equal(r, g) and np.array_equal(g, b):
                return True, pixels[:, :, 0]
            return True, cv2.cvtColor(pixels, cv2.COLOR_RGB2GRAY)
        return False, cv2.cvtColor(pixels, cv2.COLOR_RGB2GRAY)

    def _compute_mono_ratio(self, gray: np.ndarray) -> float:
        b_th = self.config.mono_black_thresh
        w_th = self.config.mono_white_thresh
        return float(np.mean((gray < b_th) | (gray > w_th)))

    def _is_antialiased_monochrome_scan(self, gray: np.ndarray) -> bool:
        """Catch B&W text/line scans stored as JPEG with slight anti-aliasing or ringing."""
        relaxed = float(np.mean((gray < 45) | (gray > 210)))
        if relaxed < 0.97:
            return False
        # Must actually contain dark foreground and bright background
        has_dark = float(np.mean(gray < 45)) >= 0.002
        has_light = float(np.mean(gray > 210)) >= 0.50
        if not (has_dark and has_light):
            return False
        # Smooth non-extreme midtones must be negligible (< 0.4%), distinguishing scans from B&W photos
        h, w = gray.shape
        if h < 3 or w < 3:
            return False
        gx = np.abs(np.diff(gray.astype(np.int16), axis=1, prepend=gray[:, :1]))
        gy = np.abs(np.diff(gray.astype(np.int16), axis=0, prepend=gray[:1, :]))
        midtone_smooth = (gray >= 45) & (gray <= 210) & (gx < 15) & (gy < 15)
        return float(np.mean(midtone_smooth)) < 0.004

    def _compute_flat_ratio(self, gray: np.ndarray) -> float:
        h, w = gray.shape
        if h < 2 or w < 2:
            return 1.0
        dx = np.abs(gray[:, 1:].astype(np.int16) - gray[:, :-1].astype(np.int16))
        dy = np.abs(gray[1:, :].astype(np.int16) - gray[:-1, :].astype(np.int16))
        flat_x = float(np.mean(dx == 0))
        flat_y = float(np.mean(dy == 0))
        return 0.5 * (flat_x + flat_y)

    def _count_unique_up_to_256(
        self, arr: np.ndarray
    ) -> tuple[int | None, np.ndarray | None, np.ndarray | None]:
        """Return (count, palette, indices) if unique colors <= 256, else (None, None, None)."""
        h, w = arr.shape[:2]
        if arr.ndim == 2:
            flat = arr.ravel()
            # Fast sample gate for large arrays
            if flat.size > 16384:
                sample = flat[:: max(1, flat.size // 4096)]
                if np.unique(sample).size > 256:
                    return None, None, None
            uniq, inv = np.unique(flat, return_inverse=True)
            if uniq.size > 256:
                return None, None, None
            return int(uniq.size), uniq.astype(np.uint8), inv.reshape(h, w).astype(np.uint8)

        flat_rgb = arr.reshape(-1, 3).astype(np.uint32)
        packed = flat_rgb[:, 0] | (flat_rgb[:, 1] << 8) | (flat_rgb[:, 2] << 16)
        if packed.size > 16384:
            sample = packed[:: max(1, packed.size // 4096)]
            if np.unique(sample).size > 256:
                return None, None, None
        uniq, inv = np.unique(packed, return_inverse=True)
        if uniq.size > 256:
            return None, None, None
        palette = np.stack(
            [uniq & 0xFF, (uniq >> 8) & 0xFF, (uniq >> 16) & 0xFF], axis=1
        ).astype(np.uint8)
        return int(uniq.size), palette, inv.reshape(h, w).astype(np.uint8)

    def _looks_like_mixed_mrc(self, gray: np.ndarray) -> bool:
        """Detect pages containing both crisp dark text strokes and smooth continuous tones."""
        # Fast proxy: check high-gradient crisp stroke pixels AND midtone continuous pixels
        edges = cv2.Laplacian(gray, cv2.CV_16S, ksize=3)
        strong_edges = float(np.mean(np.abs(edges) > 60))
        midtones = float(np.mean((gray >= 45) & (gray <= 210)))
        # Must have meaningful crisp strokes AND meaningful continuous midtones
        return strong_edges >= 0.015 and midtones >= 0.12

