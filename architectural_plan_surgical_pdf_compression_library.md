# Architectural & Development Plan: Surgical PDF Compression Library (`SurgiPDF`)

## 1. Vision & Core Design Principles

The goal of **`SurgiPDF`** is to achieve the highest mathematically and perceptually possible **quality-to-size ratio** on *any* PDF (born-digital, scanned, or hybrid) without relying on legacy compatibility compromises.

Every module in the library is governed by **six strict invariants**:

1. **Imperceptible Visual Loss Only:** Lossy compression is preferred over lossless whenever it yields substantial size savings with zero perceptible degradation (targeting $\ge 42\text{ dB}$ PSNR / $\ge 0.995$ MS-SSIM on continuous-tone imagery, and $100\%$ pixel-exactness on sharp UI/diagrams).

2. **Monotonic Size Guarantee (Strict Rollback):** Every transformed stream must satisfy $\text{size}_{\text{new}} < \text{size}_{\text{old}}$ (unless downsampling an image exceeding $350\text{ DPI}$). If a re-encoded stream is larger, it is automatically discarded in favor of the original.

3. **Zero Generation Loss:** Already-optimal streams (e.g., healthy `JPEG`, `JPEG 2000`, `JBIG2`, or compact `Flate` under $350\text{ DPI}$) are detected and bypassed immediately—saving both visual fidelity and CPU time.

4. **Content-Aware Codec & Bit-Depth Routing:** Every raster is classified by its *true pixel content* (not just its current PDF header) to catch disguised assets—such as a 1-bit scan stored as an RGB `JPEG` or a 4-color UI diagram stored as 24-bit RGB.

5. **Holistic Object Coverage:** Rasters, soft masks (`/SMask`), vector paths, content streams, embedded fonts, ICC color profiles, and structural dictionaries are all surgically optimized.

6. **Future-Ready Codec Abstraction:** Codec targets are decoupled behind a clean backend interface—using **`JPEG 2000` (`JPXDecode`)**, **`JBIG2` (`JBIG2Decode`)**, and **`Zopfli` (`FlateDecode`)** today, with drop-in adapters ready for **`JPEG XL`** and **`Brotli`** once PDF reader support lands.

## 2. Recommended Technology Stack

To combine rapid computer-vision heuristics with C/C++-level speed and spec-compliant PDF manipulation, a **Python + Native C/C++ Bindings** architecture (or **Rust + C FFI** if deploying as a standalone binary) is optimal:

| Layer | Recommended Library / Engine | Role in `SurgiPDF` | 
| ----- | ----- | ----- | 
| **PDF DOM & Stream I/O** | **`pikepdf`** (`QPDF` C++ core) | Safe object traversal, content stream parsing, `/ObjStm` generation, and raw stream replacement. | 
| **Font Subsetting & Vector Cleanup** | **`MuPDF`** (`PyMuPDF` / `mutool`) & **`fontTools`** | TrueType/CFF glyph subsetting, font deduplication, and vector operator normalization. | 
| **Image Analysis & Resampling** | **`NumPy`** + **`Pillow`** + **`OpenCV`** | Fast color histograms, edge/gradient variance, Lanczos resampling, and 1/2/4/8-bit palette packing. | 
| **Photo / Scan Codec** | **`OpenJPEG`** (via `Pillow` / `glymur`) | Visually lossless `JPEG 2000` (`JPXDecode`) encoding with exact PSNR/rate control. | 
| **1-Bit Monochrome Codec** | **`jbig2enc`** (`libjbig2enc`) | Symbol-dictionary `JBIG2` (`JBIG2Decode`) encoding (lossless for text, conservative lossy for halftones). | 
| **Lossless Stream Compressor** | **`zopfli`** / **`libdeflate`** | Maximum-density `FlateDecode` compression for UI diagrams, vectors, fonts, and object streams. | 
| **MRC Segmentation (Optional)** | **`Leptonica`** + custom morphological masks | Splits full-page scans containing mixed text + photos into `JBIG2` foreground + `JPX` background layers. | 

## 3. High-Level Pipeline Architecture (7-Stage Flow)

`SurgiPDF` processes every PDF through a deterministic, multi-stage pipeline:

```
[Input PDF]
    │
    ▼
┌─────────────────────────────────────────────────────────────┐
│ Stage 0: Pre-Flight & True Rendered DPI Mapping             │
│  • Walk all Page & Form XObject content streams (CTM stack) │
│  • Map every Image XObject ID -> Min Effective Rendered DPI │
└─────────────────────────────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────────────────────────────┐
│ Stage 1: Structural Purge & Garbage Collection              │
│  • Delete /PieceInfo (Illustrator/InDesign app state)       │
│  • Delete /Thumb (legacy page thumbnails) & bloated XMP     │
│  • Strip ASCIIHex / ASCII85 wrapper filters                 │
└─────────────────────────────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────────────────────────────┐
│ Stage 2: Global SHA-256 Deduplication                       │
│  • Deduplicate identical /ICCBased color profiles           │
│  • Replace bloated standard sRGB profiles with compact sRGB │
│  • Deduplicate identical Image, Form, & Font streams        │
└─────────────────────────────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────────────────────────────┐
│ Stage 3: Font Subsetting & Merging                          │
│  • Scan all text operators to collect referenced glyph IDs  │
│  • Strip unused glyphs & merge duplicate font subsets       │
└─────────────────────────────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────────────────────────────┐
│ Stage 4: Vector & Content Stream Optimization               │
│  • Round vector coordinates to 2–3 decimal places           │
│  • Cull paths completely outside /CropBox                   │
│  • Re-compress all content streams with Zopfli (Flate)      │
└─────────────────────────────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────────────────────────────┐
│ Stage 5: Surgical Raster & MRC Engine (Core Optimizer)      │
│  • Fast-skip already-optimal streams (<= 350 DPI)           │
│  • Downsample > 350 DPI images via Lanczos                  │
│  • Classify content -> Route to JBIG2, Indexed Flate, or JPX│
│  • Optimize /SMask transparency masks independently         │
│  • Enforce strict size-rollback gatekeeper                  │
└─────────────────────────────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────────────────────────────┐
│ Stage 6: Final Packaging & Perceptual Audit                 │
│  • Pack dictionaries into PDF 1.5+ Object Streams (/ObjStm) │
│  • Generate compressed Cross-Reference Stream (/XRef)       │
│  • Emit JSON telemetry report (savings per object category) │
└─────────────────────────────────────────────────────────────┘


```

## 4. Deep Dive: Stage 5 Raster Classification & Routing Engine

The raster engine evaluates each unique Image XObject (and its `/SMask` if present) using a 4-step decision tree:

### Step 1: Fast-Skip Gate (Idempotency)

If `min_effective_dpi <= 350`:

* **Skip immediately** if `/Filter` is already `/JBIG2Decode` or `/JPXDecode`.

* **Skip immediately** if `/Filter` is `/DCTDecode` (`JPEG`), `bits_per_pixel <= 2.2`, and the image is not a grayscale/near-binary candidate (prevents generation loss).

* **Skip immediately** if `/Filter` is `/FlateDecode` with `1-bit` depth or compact `/Indexed` palette and bytes-per-pixel is already minimal.

### Step 2: DPI Normalization ($350\text{ DPI}$ Ceiling)

* Using the Current Transformation Matrix (`cm` operators) collected in Stage 0, compute the effective DPI for each placement $i$ of the image:

  $$
  \text{DPI}_{i} = \max\left(\frac{W_{\text{px}}}{W_{\text{in},i}},\ \frac{H_{\text{px}}}{H_{\text{in},i}}\right)
  $$

* Retain the **minimum** across all placements ($\text{DPI}_{\text{min}} = \min_i \text{DPI}_i$), which corresponds to the image's **largest** physical rendering on any page.

* If $\text{DPI}_{\text{min}} > 350$, resize using high-precision **Lanczos** resampling (or area averaging for $\ge 2\times$ reduction) so its largest placement renders at exactly $350\text{ DPI}$ (and any smaller placements render at $> 350\text{ DPI}$).

### Step 3: Pixel & Gradient Content Classifier

Decode the candidate image into a NumPy array and classify it into one of **five buckets**:

1. **`MONO_1BIT` (Disguised or True 1-Bit Monochrome):**

   * *Detection:* $\vert{}R - G\vert{} \le 4$ and $\vert{}G - B\vert{} \le 4$ across all pixels, AND $\ge 99.5\%$ of pixels fall into pure black ($< 25$) or pure white ($> 230$)—catching B&W scans mistakenly saved as RGB JPEGs.

   * *Action:* Clean adaptive/Otsu thresholding $\rightarrow$ pack to 1-bit $\rightarrow$ encode with **`JBIG2Decode`**.

2. **`INDEXED_LOW_BIT` (1, 2, 4, or 8-Bit UI / Diagrams / Charts):**

   * *Detection:* Exact unique color count $N \le 256$ (or near-flat synthetic graphics where $\ge 90\%$ of pixels have zero local gradient).

   * *Action:* Pack pixel indices tightly into **1-bit** ($N \le 2$), **2-bit** ($N \le 4$), **4-bit** ($N \le 16$), or **8-bit** ($N \le 256$) `/Indexed` color space $\rightarrow$ apply PNG row predictors $\rightarrow$ compress with **`Zopfli` (`FlateDecode`)**.

3. **`ALPHA_MASK` (`/SMask` Transparency Channels):**

   * *Detection:* Soft mask XObject attached to a parent image.

   * *Action:* If binary ($0$ or $255$), encode as 1-bit **`JBIG2Decode`**; if smooth gradient alpha, encode as 8-bit grayscale **`JPXDecode`** (often shrinks transparent PNGs inside PDFs by $80\%+$).

4. **`MIXED_PAGE_MRC` (Optional MRC Mode for Full-Page Scans):**

   * *Detection:* Full-page raster ($\ge 150\text{ DPI}$) containing *both* high-contrast text strokes and continuous-tone photo regions.

   * *Action:* Segment into a **1-bit Foreground Mask (`JBIG2Decode`)** + **Downsampled Background/Photo Layer (`JPXDecode`)** composited via PDF stencil masking.

5. **`CONTINUOUS_TONE` (Color or Grayscale Photos & Textured Scans):**

   * *Detection:* Everything else ($> 256$ colors with smooth spatial gradients).

   * *Action:* Encode with **`JPEG 2000` (`JPXDecode`)** in visually lossless mode ($\approx 42\text{ dB}$ PSNR, 9-7 irreversible wavelet).

### Step 4: Strict Size Rollback

* Compare `len(new_stream_bytes)` against `len(original_raw_bytes)`.

* Only commit the replacement if `new_bytes < original_bytes` (or if `needs_downsample` was `True`).

## 5. Modular Repository Layout

```
surgipdf/
├── pyproject.toml                  # Package metadata, dependencies, CLI entry point
├── surgipdf/
│   ├── __init__.py
│   ├── config.py                   # Quality profiles (Imperceptible, Balanced, Future-JXL)
│   ├── pipeline.py                 # Main orchestrator coordinating Stages 0–6
│   ├── telemetry.py                # Per-stage & per-format byte savings & timing tracker
│   ├── analyzers/
│   │   ├── ctm_dpi.py              # Content stream matrix parser for min effective rendered DPI
│   │   ├── image_classifier.py     # Pixel histogram, edge entropy & disguised-1bit detector
│   │   └── pdf_auditor.py          # Identifies bloated streams, PieceInfo, and ICC duplicates
│   ├── objects/                    # Format-specific handlers dispatched by original PDF format
│   │   ├── __init__.py
│   │   ├── base.py                 # Base ObjectHandler interface (inspect, transform, rollback)
│   │   ├── registry.py             # Routes each PDF object to its original-format handler
│   │   ├── jpeg.py                 # /DCTDecode: skips healthy JPEGs, catches false-RGB 1-bit scans, resamples >350 DPI
│   │   ├── jp2.py                  # /JPXDecode: skips optimal JP2, converts lossless JP2 UI to Flate, resamples >350 DPI
│   │   ├── jbig2.py                # /JBIG2Decode: fast-skips optimal 1-bit streams (resamples only if >350 DPI)
│   │   ├── flate.py                # /FlateDecode: routes 1-bit -> JBIG2, UI -> 1/2/4/8-bit Indexed, photos -> JPX
│   │   ├── ccitt.py                # /CCITTFaxDecode (Group 3/4): upgrades lossless fax streams to JBIG2
│   │   ├── lzw.py                  # /LZWDecode: decodes legacy LZW and routes to JBIG2, Indexed Flate, or JPX
│   │   ├── rle.py                  # /RunLengthDecode: routes 1-bit to JBIG2 and color/gray runs to Indexed Flate
│   │   ├── ascii_filters.py        # /ASCIIHexDecode & /ASCII85Decode: unwraps 7-bit wrappers before inner routing
│   │   ├── smask.py                # /SMask soft masks: routes binary alpha to JBIG2 and smooth alpha to JPX
│   │   ├── vectors.py              # Page content & /Form XObjects: coordinate rounding, /CropBox culling & Zopfli
│   │   ├── fonts.py                # /FontFile, /FontFile2, /FontFile3: unused glyph subsetting & subset merging
│   │   └── icc_profile.py          # /ICCBased streams: SHA-256 deduplication & compact sRGB substitution
│   ├── codecs/                     # Target output encoders (decoupled from source object handlers)
│   │   ├── base.py                 # Abstract CodecAdapter interface (for future JXL/Brotli swap)
│   │   ├── jbig2_codec.py          # jbig2enc wrapper (headless PDF stream generator)
│   │   ├── jp2_codec.py            # OpenJPEG / Pillow JPXDecode encoder with PSNR tuning
│   │   ├── flate_indexed.py        # 1/2/4/8-bit bit-packer + PNG predictors + Zopfli
│   │   └── future_codecs.py        # Stubs for JPEG XL (JXLDecode) & Brotli (BrotliDecode)
│   ├── optimizers/                 # Document-wide structural & cross-object passes
│   │   ├── structure.py            # /PieceInfo & /Thumb purge, /ObjStm & /XRef packing
│   │   ├── deduplicator.py         # Global SHA-256 stream deduplication across pages
│   │   └── mrc_segmenter.py        # Optional foreground/background MRC page splitter
│   └── cli.py                      # CLI tool (`surgipdf input.pdf output.pdf --profile max`)
├── tests/
│   ├── fixtures/                   # Synthetic test PDFs (false-RGB scans, CAD vectors, UI, etc.)
│   ├── test_perceptual_qa.py       # Renders pages via MuPDF & asserts MS-SSIM >= 0.995
│   └── test_invariants.py          # Verifies idempotency & strict size rollback
└── benchmarks/
    └── run_benchmark.py            # Compares SurgiPDF vs. Ghostscript, OCRmyPDF, & QPDF


```

### Separation of `objects/` vs. `codecs/`

* **`objects/` (Source-Format Handlers):** Every object extracted from the PDF is inspected by `objects/registry.py` based on its **original PDF filter or subtype** (`/DCTDecode` $\rightarrow$ `jpeg.py`, `/FlateDecode` $\rightarrow$ `flate.py`, `/CCITTFaxDecode` $\rightarrow$ `ccitt.py`, `/FontFile2` $\rightarrow$ `fonts.py`, etc.). Each handler applies format-specific fast-skip rules (such as preventing generation loss in `jpeg.py` or checking `5-3` vs. `9-7` wavelets in `jp2.py`) before deciding whether to keep or re-encode the object.
* **`codecs/` (Target Encoders):** Pure encoding backends (`jbig2_codec.py`, `jp2_codec.py`, `flate_indexed.py`, and future `JPEG XL` / `Brotli` adapters) invoked by the handlers in `objects/` whenever a stream is selected for transformation.

## 6. Phased Development Roadmap

### Phase 1: Core Scaffold & Safe Raster Object Handlers (Week 1)

* Set up the `pikepdf` pipeline, `ctm_dpi.py` transformation matrix tracker (`min` effective DPI), `objects/registry.py`, and `telemetry.py`.

* Implement `objects/jpeg.py`, `objects/jp2.py`, `objects/jbig2.py`, and `objects/ascii_filters.py` paired with `jbig2_codec.py` and `jp2_codec.py` under the strict size-rollback gatekeeper.

* **Deliverable:** Working CLI that safely downsamples $> 350\text{ DPI}$ images and handles existing `JPEG`, `JP2`, and `JBIG2` streams without generation loss or bloat.

### Phase 2: Legacy/Flate Object Handlers & Bit-Packing (Week 2)

* Implement `objects/flate.py`, `objects/ccitt.py`, `objects/lzw.py`, `objects/rle.py`, and `objects/smask.py` backed by `image_classifier.py` to detect disguised 1-bit scans and sharp UI/diagrams.

* Build `flate_indexed.py` for exact **1-bit, 2-bit, 4-bit, and 8-bit** `/Indexed` color palette packing with PNG predictors and `Zopfli` compression.

* **Deliverable:** Dramatic size reductions on born-digital UI PDFs, transparent graphics (`/SMask`), and legacy fax/LZW/Flate scans.

### Phase 3: Non-Raster Object Handlers & Structural Packing (Week 3)

* Implement `objects/icc_profile.py`, `objects/fonts.py`, and `objects/vectors.py` (coordinate rounding to $2$–$3$ decimal places, `/CropBox` path culling, and `Zopfli` stream compression).

* Implement document-wide `optimizers/structure.py` (`/PieceInfo` and `/Thumb` removal, PDF 1.5+ `/ObjStm` & `/XRef` packing) and `optimizers/deduplicator.py`.

* **Deliverable:** Full-spectrum PDF optimization covering vectors, fonts, ICC profiles, and metadata bloat.

### Phase 4: Perceptual QA Suite & Benchmarking (Week 4)

* Build `test_perceptual_qa.py`: automatically renders every page of the input and output PDFs at $300\text{ DPI}$ using `MuPDF` and computes **MS-SSIM** and **Butteraugli / PSNR** scores to mathematically guarantee imperceptible visual difference.

* Benchmark against `Ghostscript`, `OCRmyPDF --optimize 3`, and `QPDF` across a diverse corpus (scanned books, CAD drawings, slide decks, financial reports).

### Phase 5: Optional MRC Mode & Future Codec Readiness (Week 5+)

* Add opt-in MRC segmentation (`optimizers/mrc_segmenter.py`) for mixed text+photo scanned pages.

* Wire up `codecs/future_codecs.py` configuration flags so switching `JPXDecode` $\rightarrow$ `JPEG XL` and `Flate` $\rightarrow$ `Brotli` is a single config toggle once reader support matures.