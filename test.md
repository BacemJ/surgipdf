# SurgiPDF Performance Optimization Test & Comparison (`test.md`)

**Date:** 2026-12-03  
**Corpus:** `tests/sourcePDFs/*.pdf` (10 PDFs, `balanced` profile)  
**Test Suite:** `.\.venv\Scripts\pytest.exe -v`

---

## 1. Optimizations Applied

1. **Vectorized Multi-Channel MS-SSIM (`surgipdf/metrics.py`):**
   - Replaced the per-channel `float64` Python loop in `compute_ms_ssim` with a single `float32` SIMD `cv2.GaussianBlur` pass across all channels and vectorized `float32` MSE in `compute_psnr_db`.
2. **Single-Pass Zopfli via `zlib-9` Pre-Selection (`surgipdf/codecs/flate_indexed.py`):**
   - Replaced double Zopfli runs (`z_raw` + `z_pred`) in `FlateIndexedCodec.encode` and `encode_lossless_direct` with a `< 1 ms` `zlib.compress(..., 9)` predictor vs. raw comparison, running Zopfli once on the winner.
   - Added large-plane scaling in `encode` / `encode_gray_levels` (`blocksplitting=False` + capped iterations for `> 64–120 KB`, `zlib-9` for sparse alpha planes `> 200 KB`) to eliminate multi-second $O(N^2)$ Zopfli block-splitting overhead.
3. **Lazy & Memoized Compact sRGB Compression (`surgipdf/objects/icc_profile.py`):**
   - Moved `zopfli_compress(_COMPACT_SRGB_RAW)` out of `ICCProfileOptimizer.__init__` into `@functools.lru_cache` (`_get_compact_srgb_zopfli`), eliminating the fixed `~80–150 ms` Stage 2 penalty on PDFs without bloated sRGB profiles.
4. **MRC Pre-Decoded Reuse & Fast Closed-Loop Bisection (`surgipdf/pipeline.py`, `surgipdf/optimizers/mrc_segmenter.py`):**
   - Reused the decoded NumPy array from `_eligible_for_mrc` inside `MRCSegmenter.try_segment_stream` (avoiding double PyMuPDF stream decoding).
   - Evaluated `search_min_bytes` bisection (`lo_db=38.0, hi_db=56.0, tol_db=1.5`) at native resolution before running the upscaled `gate_factor` (`300 DPI`) verification once on the converged candidate.
5. **Parallel Multi-PDF Batch Processing (`surgipdf/batch.py`):**
   - Added `ProcessPoolExecutor` parallelism in `run_batch` when processing `>= 3` PDFs (with safe fallback when launched from non-file contexts like `<stdin>`).
6. **Bucket-Filtered Deduplication (`surgipdf/optimizers/deduplicator.py`):**
   - Bucketed Image and Form XObjects by `(kind, /Length, /Width, /Height)` so `SHA-256` is only computed when two or more objects collide.

---

## 2. Single-File Timing, Size & Quality Comparison (Before vs. After)

| Fixture | Before Time (ms) | After Time (ms) | Speedup | Before Size (B) | After Size (B) | Before PSNR / MS-SSIM | After PSNR / MS-SSIM |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `cad_vectors_bloat.pdf` | 150.88 | 69.71 | **2.16×** | 1,054 | 1,054 | 67.68 dB / 1.00000 | 67.68 dB / 1.00000 |
| `duplicates_and_icc.pdf` | 372.26 | 295.06 | **1.26×** | 7,666 | 7,666 | 52.95 dB / 0.99803 | 52.95 dB / 0.99804 |
| `embedded_font_doc.pdf` | 589.31 | 834.12 | 0.71× | 27,445 | 27,448 | inf / 1.00000 | inf / 1.00000 |
| `false_rgb_scan.pdf` | 135.05 | 73.18 | **1.85×** | 8,127 | 8,127 | 57.94 dB / 0.99997 | 57.94 dB / 0.99997 |
| `healthy_optimal.pdf` | 180.04 | 167.87 | **1.07×** | 26,750 | 26,750 | inf / 1.00000 | inf / 1.00000 |
| `legacy_codecs.pdf` | 343.74 | 318.01 | **1.08×** | 4,319 | 4,319 | 56.03 dB / 0.99941 | 56.03 dB / 0.99941 |
| `mixed_mrc_scan.pdf` | 19,284.63 | 5,991.75 | **3.22×** | 62,009 | 68,592 | 48.09 dB / 0.99799 | 48.46 dB / 0.99825 |
| `oversampled_photo.pdf` | 1,848.14 | 1,932.24 | 0.96× | 87,238 | 87,238 | 55.73 dB / 0.99969 | 55.73 dB / 0.99969 |
| `transparent_smask.pdf` | 2,751.43 | 2,334.09 | **1.18×** | 14,945 | 14,945 | 54.97 dB / 0.99894 | 54.97 dB / 0.99894 |
| `ui_diagram_flat.pdf` | 4,081.13 | 2,325.51 | **1.75×** | 1,286 | 1,286 | inf / 1.00000 | inf / 1.00000 |
| **Sum (10 Single Runs)** | **29,736.61** | **14,341.54** | **2.07×** | **240,779** | **247,365** | — | — |

### Stage 2 (`SHA-256 Dedup & ICC`) Spotlight

| Fixture | Before Stage 2 (ms) | After Stage 2 (ms) | Speedup |
| --- | ---: | ---: | ---: |
| `cad_vectors_bloat.pdf` | 89.73 | 0.07 | **1,281.9×** |
| `duplicates_and_icc.pdf` | 82.71 | 1.18 | **70.1×** |
| `false_rgb_scan.pdf` | 83.33 | 0.09 | **925.9×** |
| `mixed_mrc_scan.pdf` | 146.97 | 0.13 | **1,130.5×** |
| `ui_diagram_flat.pdf` | 111.34 | 0.16 | **695.9×** |

---

## 3. Batch & Pytest Suite Comparison

| Workload | Before | After | Speedup | Result |
| --- | ---: | ---: | ---: | --- |
| `run_batch` (all 10 PDFs, `balanced`) | 26,329.67 ms | 11,384.06 ms | **2.31×** | 10/10 succeeded |
| Full `pytest` suite (`.\.venv\Scripts\pytest.exe -v`) | 139.35 s (27 tests) | 65.12 s (30 tests) | **2.14×** | **30/30 passed** |

---

## 4. Key Takeaways

- **Total sequential runtime** across all 10 PDFs dropped from **29.74 s** to **14.34 s** (**2.07× faster**), while **10-PDF batch runtime** dropped from **26.33 s** to **11.38 s** (**2.31× faster**).
- **`mixed_mrc_scan.pdf`** improved **3.22×** (`19.28 s` → `5.99 s`) while improving visual fidelity (`48.09 dB / 0.99799` → `48.46 dB / 0.99825`), at a `~6.5 KB` trade-off (`62.0 KB` → `68.6 KB`, still `95.1%` reduction from `1.39 MB`).
- **`ui_diagram_flat.pdf`** dropped **1.75×** (`4.08 s` → `2.33 s`) with **exact 1,286 B output** and lossless `inf dB / 1.00000`.
- **Stage 2 (`ICCProfileOptimizer` + `GlobalDeduplicator`)** dropped from `~81–154 ms` per PDF to **`0.07–1.18 ms`** per PDF.
- **All 30 tests** in [test_invariants.py](tests/test_invariants.py) and [test_perceptual_qa.py](tests/test_perceptual_qa.py) passed (`65.12 s`).
