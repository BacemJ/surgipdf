"""Perceptual quality metrics: PSNR and Wang et al. (2003) Gaussian-weighted MS-SSIM."""

from __future__ import annotations

import math

import cv2
import numpy as np


def compute_psnr_db(img1: np.ndarray, img2: np.ndarray) -> float:
    """Compute Peak Signal-to-Noise Ratio in decibels."""
    mse = float(np.mean((img1.astype(np.float64) - img2.astype(np.float64)) ** 2))
    if mse <= 1e-12:
        return float("inf")
    return 10.0 * math.log10((255.0 * 255.0) / mse)


def compute_ms_ssim(img1: np.ndarray, img2: np.ndarray, levels: int = 5) -> float:
    """Compute Wang et al. (2003) Gaussian-weighted Multi-Scale SSIM on uint8 arrays."""
    if img1.shape != img2.shape:
        raise ValueError(f"Shape mismatch: {img1.shape} vs {img2.shape}")
    if img1.ndim == 2:
        a = img1[:, :, None].astype(np.float64)
        b = img2[:, :, None].astype(np.float64)
    else:
        a = img1.astype(np.float64)
        b = img2.astype(np.float64)

    weights = np.array([0.0448, 0.2856, 0.3001, 0.2363, 0.1333], dtype=np.float64)
    h, w, c = a.shape
    max_levels = min(levels, int(math.floor(math.log2(max(2, min(h, w) / 11.0)))) + 1)
    max_levels = max(1, max_levels)

    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2

    def _scale_terms(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
        ch, cw, chn = x.shape
        k = min(11, ch, cw)
        if k % 2 == 0:
            k -= 1
        if k < 3:
            eq = 1.0 if np.allclose(x, y, atol=1.0) else 0.99
            return eq, eq
        l_vals: list[float] = []
        cs_vals: list[float] = []
        for idx in range(chn):
            xi = x[:, :, idx]
            yi = y[:, :, idx]
            mu_x = cv2.GaussianBlur(xi, (k, k), 1.5, borderType=cv2.BORDER_REFLECT)
            mu_y = cv2.GaussianBlur(yi, (k, k), 1.5, borderType=cv2.BORDER_REFLECT)
            mu_x2 = mu_x * mu_x
            mu_y2 = mu_y * mu_y
            mu_xy = mu_x * mu_y
            sig_x2 = np.maximum(
                0.0,
                cv2.GaussianBlur(xi * xi, (k, k), 1.5, borderType=cv2.BORDER_REFLECT) - mu_x2,
            )
            sig_y2 = np.maximum(
                0.0,
                cv2.GaussianBlur(yi * yi, (k, k), 1.5, borderType=cv2.BORDER_REFLECT) - mu_y2,
            )
            sig_xy = (
                cv2.GaussianBlur(xi * yi, (k, k), 1.5, borderType=cv2.BORDER_REFLECT) - mu_xy
            )

            sl = slice(k // 2, ch - k // 2) if ch > k else slice(None)
            sc = slice(k // 2, cw - k // 2) if cw > k else slice(None)
            l_map = (2.0 * mu_xy + c1) / (mu_x2 + mu_y2 + c1)
            cs_map = np.maximum(0.0, (2.0 * sig_xy + c2) / (sig_x2 + sig_y2 + c2))
            l_vals.append(float(np.mean(l_map[sl, sc])))
            cs_vals.append(float(np.mean(cs_map[sl, sc])))
        return float(np.mean(l_vals)), float(np.mean(cs_vals))

    cs_list: list[float] = []
    l_last = 1.0
    cur_a, cur_b = a, b
    for lvl in range(max_levels):
        l_val, cs_val = _scale_terms(cur_a, cur_b)
        cs_list.append(max(1e-6, min(1.0, cs_val)))
        l_last = max(1e-6, min(1.0, l_val))
        if lvl < max_levels - 1:
            nh, nw = cur_a.shape[0] // 2, cur_a.shape[1] // 2
            if nh < 3 or nw < 3:
                break
            cur_a = cur_a[: nh * 2, : nw * 2].reshape(nh, 2, nw, 2, c).mean(axis=(1, 3))
            cur_b = cur_b[: nh * 2, : nw * 2].reshape(nh, 2, nw, 2, c).mean(axis=(1, 3))

    n_used = len(cs_list)
    w_fin = weights[:n_used]
    w_fin = w_fin / np.sum(w_fin)
    cs_arr = np.array(cs_list, dtype=np.float64)
    return float((l_last ** w_fin[-1]) * np.prod(cs_arr ** w_fin))

