# SurgiPDF

Surgical, content-aware PDF compression library and CLI built to maximize quality-to-size ratio across born-digital, scanned, and hybrid PDFs without perceptible visual degradation.

## Core Invariants

1. **Imperceptible Visual Loss Only:** Targets `>= 42 dB` PSNR and `>= 0.995` MS-SSIM on continuous-tone imagery, and 100% pixel-exactness on sharp UI/diagrams.
2. **Monotonic Size Guarantee (Strict Rollback):** Transformed streams are committed only when `size_new < size_old` (unless downsampling an image above the configured DPI ceiling, default `350 DPI`).
3. **Zero Generation Loss:** Already-optimal streams (`JBIG2Decode`, `JPXDecode`, healthy `DCTDecode`, compact `/Indexed` `FlateDecode`) under `350 DPI` are fast-skipped.
4. **Content-Aware Codec & Bit-Depth Routing:** Classifies decoded pixel content (not just PDF headers) to catch disguised 1-bit scans in RGB JPEGs and pack low-color UI into 1/2/4/8-bit `/Indexed` streams.
5. **Holistic Object Coverage:** Optimizes rasters, `/SMask` transparency channels, vector paths, content streams, embedded fonts, `/ICCBased` profiles, and structural dictionaries.
6. **Future-Ready Codec Abstraction:** Decoupled codec adapters for `JBIG2Decode`, `JPXDecode`, and `Zopfli` (`FlateDecode`), with experimental adapters for `JXLDecode` (JPEG XL) and `BrotliDecode`.

## Installation

```powershell
python -m venv .venv
.\.venv\Scripts\pip.exe install -e .
```

Optional future-codec plugins (`pillow-jxl-plugin`, `brotli`):

```powershell
.\.venv\Scripts\pip.exe install -e ".[future,dev]"
```

### Windows 11 Portable App & Right-Click Menu

#### For End Users (Portable Install — No Python Required)
1. **Download `surgiPDF-Prtable-win11.zip`** from the [GitHub Releases](https://github.com/BacemJ/surgipdf/releases) page (or [direct latest download](https://github.com/BacemJ/surgipdf/releases/latest/download/surgiPDF-Prtable-win11.zip)).
2. **Extract** the `surgiPDF-Prtable` folder to a **permanent location** on your PC (for example, `C:\Apps\surgiPDF-Prtable\`).
   *(Keep the folder there — the Windows context menu links directly to `surgipdf.exe` inside it.)*
3. **Double-click `surgipdf.exe`** inside `surgiPDF-Prtable\`.
   - Running `surgipdf.exe` with no arguments automatically registers **`SurgiPDF > Overwrite original PDF, Save as -surgiPDF`** in your Windows 11 Explorer right-click menu (`HKCU`, no admin rights required). Both options always use the **`max`** profile.
4. **Use in File Explorer:**
   - Right-click any `.pdf` file, any folder, or empty space inside a folder → **Show more options** (or `Shift + Right-Click`) → **`SurgiPDF`** → **`Overwrite original PDF`** or **`Save as -surgiPDF`**.
   - On a folder, `SurgiPDF` recursively processes the folder and all subfolders using `--profile max`: **`Overwrite original PDF`** atomically replaces each source PDF, while **`Save as -surgiPDF`** writes `<name>-surgiPDF.pdf` alongside each source file and skips already-processed `-surgiPDF` / `-surgiPDF-*` outputs.
5. **Uninstall the Explorer menu entries (optional):**
   ```powershell
   .\surgipdf.exe --uninstall-context-menu
   ```

#### Building the Portable App from Source
```powershell
powershell -ExecutionPolicy Bypass -File packaging\windows\build_win11.ps1
```
This outputs `dist\Windows\surgiPDF-Prtable\` and packages it into `dist\Windows\surgiPDF-Prtable-win11.zip`. Pushing a `v*` tag (`git tag v0.1.0; git push origin v0.1.0`) also builds and attaches this zip to GitHub Releases automatically via `.github/workflows/release-win11.yml`.

## CLI Usage

```powershell
# Balanced profile (default: 350 DPI ceiling, >= 42 dB PSNR / >= 0.995 MS-SSIM)
surgipdf input.pdf output.pdf --profile balanced

# Maximum compression (300 DPI ceiling, 2-decimal vector rounding, MRC enabled)
surgipdf input.pdf output.pdf --profile max --verify-qa --report-json report.json

# Pre-flight bloat audit without writing an output PDF
surgipdf input.pdf --audit-only
```

### Profiles

- `imperceptible`: `350 DPI` max, `45.0 dB` PSNR / `0.997` MS-SSIM target, preserves XMP metadata.
- `balanced`: `350 DPI` max, `42.0 dB` PSNR / `0.995` MS-SSIM target, purges bloated XMP metadata.
- `max`: `300 DPI` max, `2`-decimal vector coordinate rounding, `25` Zopfli iterations, opt-in MRC enabled.
- `future-jxl`: Experimental profile emitting `/JXLDecode` and `/BrotliDecode` streams.

## Python API

```python
from surgipdf import CompressionConfig, QualityProfile, compress_pdf

config = CompressionConfig.from_profile(QualityProfile.BALANCED, verify_perceptual=True)
telemetry = compress_pdf("input.pdf", "output.pdf", config=config)
print(telemetry.to_json())
```

## 7-Stage Pipeline

- **Stage 0:** Content stream & nested `/Form` XObject CTM parsing for minimum effective rendered DPI.
- **Stage 1:** Structural purge (`/PieceInfo`, `/Thumb`, bloated XMP `/Metadata`) and `/ASCIIHexDecode` / `/ASCII85Decode` unwrapping.
- **Stage 2:** Global SHA-256 deduplication of Image/Form XObjects and compact sRGB replacement for bloated `/ICCBased` profiles.
- **Stage 3:** `fontTools` glyph subsetting (`retain_gids=True`) and font stream deduplication.
- **Stage 4:** Vector coordinate rounding, off-`/CropBox` path culling, and Zopfli content stream recompression.
- **Stage 5:** Surgical raster & `/SMask` optimization (`JBIG2Decode`, 1/2/4/8-bit `/Indexed` + PNG Predictor 15 + Zopfli, `JPXDecode`, and optional MRC splitting) with strict size rollback.
- **Stage 6:** PDF 1.5+ `/ObjStm` & `/XRef` packaging, JSON telemetry, and optional MuPDF perceptual QA.

## Testing & Benchmarks

```powershell
# Run invariant and 300 DPI perceptual QA suite
.\.venv\Scripts\pytest.exe -v

# Run corpus benchmark against QPDF and Ghostscript
.\.venv\Scripts\python.exe benchmarks\run_benchmark.py
```

## Architecture & Implemented Modules

- **Core Pipeline, Config, Metrics & CLI:**
  - `surgipdf/config.py`: `QualityProfile` (`imperceptible`, `balanced`, `max`, `future-jxl`) and `CompressionConfig`.
  - `surgipdf/pipeline.py`: 7-stage `SurgiPDFPipeline` (`compress_pdf`) orchestrating Stages 0–6, Stage 5 `pikepdf`/`pymupdf` stream syncing, micro-PDF rollback guard, and optional perceptual audit.
  - `surgipdf/telemetry.py` & `surgipdf/metrics.py`: Per-stage/per-category JSON telemetry plus PSNR and Wang et al. Gaussian-weighted MS-SSIM.
  - `surgipdf/cli.py`: `surgipdf` CLI (`--profile`, `--max-dpi`, `--mrc`, `--jbig2-mode`, `--verify-qa`, `--report-json`, `--audit-only`).

- **Analyzers (`surgipdf/analyzers/`):**
  - `ctm_dpi.py`: Content stream & nested `/Form` XObject CTM tracker computing minimum effective rendered DPI per image and `/SMask`.
  - `image_classifier.py`: Pixel/gradient classifier routing rasters into `MONO_1BIT`, `INDEXED_LOW_BIT`, `ALPHA_MASK`, `MIXED_PAGE_MRC`, and `CONTINUOUS_TONE`.
  - `pdf_auditor.py`: Pre-flight structural, duplicate, ICC, font, and filter inventory auditor.

- **Decoupled Codecs (`surgipdf/codecs/`):**
  - `base.py`: `CodecAdapter` and `CodecResult` interface.
  - `jbig2_codec.py`: Supports external `jbig2enc` (`jbig2`) when available, plus built-in headless ITU-T T.88 MQ arithmetic coding (`Template 2 + TPGDON`) and single-strip Group 4 `MMR=1` (`libtiff`) encoding.
  - `jp2_codec.py`: OpenJPEG/Pillow `JPXDecode` encoder enforcing target PSNR and MS-SSIM floors.
  - `flate_indexed.py`: 1/2/4/8-bit `/Indexed` palette packer with vectorized PNG row predictors (`/Predictor 15`) and `Zopfli` compression.
  - `future_codecs.py`: Working drop-in adapters for `JPEGXLCodec` (`/JXLDecode` via `pillow_jxl`) and `BrotliCodec` (`/BrotliDecode` via `brotli`).

- **Format-Specific Object Handlers (`surgipdf/objects/`):**
  - `registry.py` & `base.py`: Source-filter dispatch, `> 350 DPI` Lanczos/area downsampling, and strict monotonic size rollback (`commit_with_rollback`).
  - Raster handlers: `ascii_filters.py`, `jpeg.py`, `jp2.py`, `jbig2.py`, `flate.py`, `ccitt.py`, `lzw.py`, `rle.py`, `smask.py`.
  - Non-raster handlers: `icc_profile.py` (compact sRGB replacement + SHA-256 dedup), `fonts.py` (`fontTools` `retain_gids` subsetting + Zopfli + font dedup), `vectors.py` (coordinate rounding, off-`/CropBox` path culling, Zopfli/Brotli).

- **Document Optimizers (`surgipdf/optimizers/`):**
  - `structure.py`: `/PieceInfo`, `/Thumb`, XMP `/Metadata` purge, and PDF 1.5+ `/ObjStm` & `/XRef` packing (`recompress_flate=False`).
  - `deduplicator.py`: Global SHA-256 deduplication across Image & Form XObjects.
  - `mrc_segmenter.py`: Opt-in Mixed Raster Content splitter (`JBIG2Decode` foreground + inpainted `JPXDecode` background Form XObject).

## Verification & Benchmark Results

- **Pytest Suite** (`.\.venv\Scripts\pytest.exe -v` across `tests/test_invariants.py` and `tests/test_perceptual_qa.py`):
  - **26 passed in 86.33s**, covering strict size rollback, idempotency/fast-skipping on healthy JPEG/JP2, disguised 1-bit scans, 1/2/4/8-bit `/Indexed` exactness, tall JBIG2 MMR & MQ round-trips, binary/gradient `/SMask`, nested Form CTM `> 350 DPI` downsampling, legacy CCITT/LZW/RLE/ASCII wrappers, SHA-256 deduplication & ICC optimization, font subsetting text integrity, vector coordinate rounding & `/CropBox` culling, opt-in MRC, `/JXLDecode` & `/BrotliDecode` flags, CLI `--audit-only`/`--verify-qa`, 300 DPI MuPDF MS-SSIM/PSNR/pixel-exact checks, and Ghostscript `gswin64c.exe` error-free rendering.

- **Corpus Benchmark** (`.\.venv\Scripts\python.exe benchmarks\run_benchmark.py` against synthetic fixtures from `tests/fixtures/generator.py`; `ocrmypdf` was not installed on the test machine; format: `Size (Savings%, PSNR, MS-SSIM)`):

| Fixture | Input | SurgiPDF (`balanced`) | SurgiPDF (`max`) | QPDF (`pikepdf`) | Ghostscript (`/printer`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `cad_vectors_bloat.pdf` | 23.8K | 1.0K (95.7%, 67.7 dB, 1.0000) | 1.0K (95.8%, 59.8 dB, 1.0000) | 9.0K (62.2%, inf, 1.0000) | 8.2K (65.6%, inf, 1.0000) |
| `duplicates_and_icc.pdf` | 543.7K | 7.5K (98.6%, 53.0 dB, 0.9980) | 6.9K (98.7%, 52.5 dB, 0.9978) | 383.4K (29.5%, inf, 1.0000) | 66.3K (87.8%, inf, 1.0000) |
| `embedded_font_doc.pdf` | 572.3K | 26.8K (95.3%, inf, 1.0000) | 26.8K (95.3%, inf, 1.0000) | 561.0K (2.0%, inf, 1.0000) | 19.9K (96.5%, 73.6 dB, 1.0000) |
| `false_rgb_scan.pdf` | 272.0K | 7.9K (97.1%, 57.9 dB, 1.0000) | 7.9K (97.1%, 57.9 dB, 1.0000) | 272.1K (-0.0%, inf, 1.0000) | 276.6K (-1.7%, inf, 1.0000) |
| `healthy_optimal.pdf` | 26.1K | 26.1K (0.0%, inf, 1.0000) | 26.1K (0.0%, inf, 1.0000) | 26.1K (0.0%, inf, 1.0000) | 30.6K (-17.3%, inf, 1.0000) |
| `legacy_codecs.pdf` | 124.7K | 4.2K (96.6%, 56.0 dB, 0.9994) | 4.1K (96.7%, 55.9 dB, 0.9994) | 86.7K (30.5%, inf, 1.0000) | 26.2K (79.0%, inf, 1.0000) |
| `mixed_mrc_scan.pdf` | 1360.7K | 60.6K (95.5%, 48.1 dB, 0.9980) | 60.6K (95.5%, 48.1 dB, 0.9980) | 1313.0K (3.5%, inf, 1.0000) | 132.3K (90.3%, 42.7 dB, 0.9958) |
| `oversampled_photo.pdf` | 291.4K | 85.2K (70.8%, 55.7 dB, 0.9997) | 53.0K (81.8%, 54.5 dB, 0.9996) | 291.4K (-0.0%, inf, 1.0000) | 467.9K (-60.6%, 55.8 dB, 0.9996) |
| `transparent_smask.pdf` | 283.2K | 14.6K (94.8%, 55.0 dB, 0.9989) | 13.6K (95.2%, 53.8 dB, 0.9987) | 261.8K (7.6%, inf, 1.0000) | 130.2K (54.0%, inf, 1.0000) |
| `ui_diagram_flat.pdf` | 900.7K | 1.3K (99.9%, inf, 1.0000) | 1.3K (99.9%, inf, 1.0000) | 5.7K (99.4%, inf, 1.0000) | 10.0K (98.9%, inf, 1.0000) |

