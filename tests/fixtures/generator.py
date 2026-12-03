"""Synthetic PDF fixture generator for SurgiPDF tests and benchmarks."""

from __future__ import annotations

import base64
import binascii
import io
import os
import struct
import zlib
from pathlib import Path

import numpy as np
import pikepdf
from PIL import Image, ImageCms, ImageDraw, ImageFont


SOURCE_PDFS_DIR = Path(__file__).resolve().parent.parent / "sourcePDFs"
FIXTURES_DIR = SOURCE_PDFS_DIR


def _lzw_compress(data: bytes) -> bytes:
    """Minimal TIFF/PDF LZW encoder (EarlyChange=1) for creating legacy /LZWDecode fixtures."""
    clear_code = 256
    eod_code = 257
    table = {bytes([i]): i for i in range(256)}
    next_code = 258
    code_size = 9

    bit_buf = 0
    bit_cnt = 0
    out = bytearray()

    def write_code(code: int, size: int) -> None:
        nonlocal bit_buf, bit_cnt
        bit_buf = (bit_buf << size) | code
        bit_cnt += size
        while bit_cnt >= 8:
            bit_cnt -= 8
            out.append((bit_buf >> bit_cnt) & 0xFF)
            bit_buf &= (1 << bit_cnt) - 1

    write_code(clear_code, code_size)
    w = b""
    for b in data:
        k = bytes([b])
        wk = w + k
        if wk in table:
            w = wk
        else:
            write_code(table[w], code_size)
            if next_code < 4096:
                table[wk] = next_code
                next_code += 1
                # EarlyChange=1 bumps bit width one code earlier
                if next_code == (1 << code_size) and code_size < 12:
                    code_size += 1
            else:
                write_code(clear_code, code_size)
                table = {bytes([i]): i for i in range(256)}
                next_code = 258
                code_size = 9
            w = k
    if w:
        write_code(table[w], code_size)
    write_code(eod_code, code_size)
    if bit_cnt > 0:
        out.append((bit_buf << (8 - bit_cnt)) & 0xFF)
    return bytes(out)


def _rle_compress(data: bytes) -> bytes:
    """PackBits RLE encoder compatible with PDF /RunLengthDecode."""
    out = bytearray()
    i = 0
    n = len(data)
    while i < n:
        # Look for run of identical bytes >= 3
        run_len = 1
        while i + run_len < n and data[i + run_len] == data[i] and run_len < 128:
            run_len += 1
        if run_len >= 3:
            out.append(257 - run_len)
            out.append(data[i])
            i += run_len
        else:
            lit_start = i
            lit_len = 0
            while i < n and lit_len < 128:
                # Stop literal before a run of 3+
                if i + 2 < n and data[i] == data[i + 1] == data[i + 2]:
                    break
                lit_len += 1
                i += 1
            if lit_len > 0:
                out.append(lit_len - 1)
                out.extend(data[lit_start : lit_start + lit_len])
    out.append(128)  # EOD
    return bytes(out)


def _extract_tiff_group4(pil_1bit: Image.Image) -> bytes:
    buf = io.BytesIO()
    pil_1bit.save(buf, format="TIFF", compression="group4")
    raw = buf.getvalue()
    endian = "<" if raw[:2] == b"II" else ">"
    ifd = struct.unpack(endian + "I", raw[4:8])[0]
    n = struct.unpack(endian + "H", raw[ifd : ifd + 2])[0]
    offs, cnts = [], []
    for i in range(n):
        pos = ifd + 2 + i * 12
        t, tp, c, v = struct.unpack(endian + "HHII", raw[pos : pos + 12])
        val = struct.unpack(endian + "H", raw[pos + 8 : pos + 10])[0] if (tp == 3 and c == 1) else v
        if t == 273:
            if c == 1:
                offs = [val]
            else:
                fmt = endian + ("H" * c if tp == 3 else "I" * c)
                offs = list(struct.unpack(fmt, raw[v : v + struct.calcsize(fmt)]))
        elif t == 279:
            if c == 1:
                cnts = [val]
            else:
                fmt = endian + ("H" * c if tp == 3 else "I" * c)
                cnts = list(struct.unpack(fmt, raw[v : v + struct.calcsize(fmt)]))
    return b"".join(raw[o : o + c] for o, c in zip(offs, cnts))


def _make_photo_array(w: int, h: int, seed: int = 7) -> np.ndarray:
    """Create smooth natural-looking continuous-tone gradient + soft textures."""
    y = np.linspace(0, 1, h, dtype=np.float32)[:, None]
    x = np.linspace(0, 1, w, dtype=np.float32)[None, :]
    r = 128 + 90 * np.sin(2.5 * x + 1.2 * y) * np.cos(1.8 * y)
    g = 120 + 85 * np.cos(2.0 * x - 1.5 * y)
    b = 135 + 80 * np.sin(3.0 * y + 0.8 * x)
    rng = np.random.default_rng(seed)
    # Soft correlated low-amplitude texture (smooth Gaussian-like)
    tex = rng.normal(0, 4.0, (h // 4, w // 4, 3)).astype(np.float32)
    tex_up = np.array(
        Image.fromarray(np.clip(tex + 128, 0, 255).astype(np.uint8)).resize(
            (w, h), Image.Resampling.BICUBIC
        ),
        dtype=np.float32,
    ) - 128.0
    rgb = np.stack([r, g, b], axis=2) + tex_up * 0.6
    return np.clip(rgb, 0, 255).astype(np.uint8)


def _load_scan_font(size: int = 24) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    arial = Path(r"C:\Windows\Fonts\arial.ttf")
    if arial.is_file():
        return ImageFont.truetype(str(arial), size=size)
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _make_monochrome_scan_image(w: int = 800, h: int = 1000) -> Image.Image:
    """Create crisp B&W scanned-document image with lines, boxes, and readable strokes."""
    im = Image.new("L", (w, h), 255)
    draw = ImageDraw.Draw(im)
    font = _load_scan_font(size=22)
    draw.rectangle([40, 40, w - 40, h - 40], outline=0, width=4)
    draw.line([40, 120, w - 40, 120], fill=0, width=3)
    for row in range(160, h - 80, 56):
        draw.text((65, row), f"SURGIPDF LINE {row:04d} - ARCHIVAL MONO SCAN", fill=0, font=font)
        draw.rectangle([60, row + 30, w - 60, row + 33], fill=0)
    # Threshold to genuine 1-bit monochrome scan pixels (0 or 255)
    arr = np.where(np.array(im, dtype=np.uint8) < 128, 0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="L")


def _make_ui_diagram(w: int = 640, h: int = 480) -> np.ndarray:
    """Create a crisp 4-color UI/diagram RGB raster."""
    im = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(im)
    blue = (24, 92, 200)
    slate = (45, 55, 72)
    teal = (16, 165, 145)
    # Draw crisp non-antialiased blocks & gridlines (4 exact colors!)
    for x in range(32, w - 32, 64):
        draw.line([x, 32, x, h - 32], fill=slate, width=2)
    for y in range(32, h - 32, 64):
        draw.line([32, y, w - 32, y], fill=slate, width=2)
    draw.rectangle([64, 64, 256, 224], fill=blue, outline=slate, width=3)
    draw.rectangle([320, 96, 544, 288], fill=teal, outline=slate, width=3)
    draw.rectangle([128, 300, 480, 416], fill=blue, outline=slate, width=3)
    return np.array(im, dtype=np.uint8)


def _embed_rgb_flate(pdf: pikepdf.Pdf, arr: np.ndarray, use_zlib: bool = True) -> pikepdf.Stream:
    h, w = arr.shape[:2]
    raw = arr.tobytes()
    data = zlib.compress(raw, level=6) if use_zlib else raw
    st = pikepdf.Stream(pdf, data)
    st["/Type"] = pikepdf.Name.XObject
    st["/Subtype"] = pikepdf.Name.Image
    st["/Width"] = w
    st["/Height"] = h
    st["/ColorSpace"] = pikepdf.Name.DeviceRGB
    st["/BitsPerComponent"] = 8
    if use_zlib:
        st["/Filter"] = pikepdf.Name.FlateDecode
    return st


def build_false_rgb_scan(path: Path) -> Path:
    """1-bit black-and-white scan erroneously saved as bloated RGB JPEG."""
    im_gray = _make_monochrome_scan_image(800, 1000)
    im_rgb = im_gray.convert("RGB")
    buf = io.BytesIO()
    im_rgb.save(buf, format="JPEG", quality=98, subsampling=0)
    pdf = pikepdf.Pdf.new()
    pdf.add_blank_page(page_size=(576, 720))  # 100 DPI physical
    st = pikepdf.Stream(pdf, buf.getvalue())
    st["/Type"] = pikepdf.Name.XObject
    st["/Subtype"] = pikepdf.Name.Image
    st["/Width"] = 800
    st["/Height"] = 1000
    st["/ColorSpace"] = pikepdf.Name.DeviceRGB
    st["/BitsPerComponent"] = 8
    st["/Filter"] = pikepdf.Name.DCTDecode
    pdf.pages[0].Resources = pikepdf.Dictionary(XObject=pikepdf.Dictionary(Im0=st))
    pdf.pages[0].Contents = pdf.make_stream(b"q 576 0 0 720 0 0 cm /Im0 Do Q")
    pdf.save(path)
    return path


def build_ui_diagram_flat(path: Path) -> Path:
    """Sharp 4-color UI diagram stored as bloated uncompressed/Flate 24-bit RGB."""
    arr = _make_ui_diagram(640, 480)
    pdf = pikepdf.Pdf.new()
    pdf.add_blank_page(page_size=(320, 240))  # 144 DPI
    st = _embed_rgb_flate(pdf, arr, use_zlib=False)  # completely uncompressed bloated RGB!
    pdf.pages[0].Resources = pikepdf.Dictionary(XObject=pikepdf.Dictionary(Im0=st))
    pdf.pages[0].Contents = pdf.make_stream(b"q 320 0 0 240 0 0 cm /Im0 Do Q")
    pdf.save(path, compress_streams=False)
    return path


def build_transparent_smask(path: Path) -> Path:
    """Two RGB images with binary /SMask and smooth gradient /SMask."""
    pdf = pikepdf.Pdf.new()
    pdf.add_blank_page(page_size=(400, 300))

    # Image 1: binary SMask (sharp circle/rect)
    rgb1 = _make_photo_array(256, 256, seed=1)
    im1 = _embed_rgb_flate(pdf, rgb1, use_zlib=True)
    alpha1 = np.zeros((256, 256), dtype=np.uint8)
    alpha1[32:224, 32:224] = 255
    sm1 = pikepdf.Stream(pdf, zlib.compress(alpha1.tobytes(), level=1))
    sm1["/Type"] = pikepdf.Name.XObject
    sm1["/Subtype"] = pikepdf.Name.Image
    sm1["/Width"] = 256
    sm1["/Height"] = 256
    sm1["/ColorSpace"] = pikepdf.Name.DeviceGray
    sm1["/BitsPerComponent"] = 8
    sm1["/Filter"] = pikepdf.Name.FlateDecode
    im1["/SMask"] = sm1

    # Image 2: smooth radial gradient SMask
    rgb2 = _make_photo_array(256, 256, seed=2)
    im2 = _embed_rgb_flate(pdf, rgb2, use_zlib=True)
    yy, xx = np.mgrid[0:256, 0:256]
    dist = np.sqrt((xx - 128) ** 2 + (yy - 128) ** 2) / 128.0
    alpha2 = np.clip((1.0 - dist) * 255.0, 0, 255).astype(np.uint8)
    sm2 = pikepdf.Stream(pdf, zlib.compress(alpha2.tobytes(), level=1))
    sm2["/Type"] = pikepdf.Name.XObject
    sm2["/Subtype"] = pikepdf.Name.Image
    sm2["/Width"] = 256
    sm2["/Height"] = 256
    sm2["/ColorSpace"] = pikepdf.Name.DeviceGray
    sm2["/BitsPerComponent"] = 8
    sm2["/Filter"] = pikepdf.Name.FlateDecode
    im2["/SMask"] = sm2

    pdf.pages[0].Resources = pikepdf.Dictionary(XObject=pikepdf.Dictionary(Im1=im1, Im2=im2))
    pdf.pages[0].Contents = pdf.make_stream(
        b"q 160 0 0 160 20 70 cm /Im1 Do Q\n"
        b"q 160 0 0 160 210 70 cm /Im2 Do Q\n"
    )
    pdf.save(path, compress_streams=False)
    return path


def build_oversampled_photo(path: Path) -> Path:
    """High-res photo (1400x1400) rendered at 2x2 inches (700 DPI) via nested Form XObject."""
    arr = _make_photo_array(1400, 1400, seed=11)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=96)
    pdf = pikepdf.Pdf.new()
    pdf.add_blank_page(page_size=(300, 300))

    img = pikepdf.Stream(pdf, buf.getvalue())
    img["/Type"] = pikepdf.Name.XObject
    img["/Subtype"] = pikepdf.Name.Image
    img["/Width"] = 1400
    img["/Height"] = 1400
    img["/ColorSpace"] = pikepdf.Name.DeviceRGB
    img["/BitsPerComponent"] = 8
    img["/Filter"] = pikepdf.Name.DCTDecode

    # Form XObject renders unit image scaled by 144x144 pt (2x2 inches -> 700 DPI)
    form = pdf.make_stream(b"q 144 0 0 144 0 0 cm /Photo Do Q")
    form["/Type"] = pikepdf.Name.XObject
    form["/Subtype"] = pikepdf.Name.Form
    form["/BBox"] = pikepdf.Array([0, 0, 144, 144])
    form["/Resources"] = pikepdf.Dictionary(XObject=pikepdf.Dictionary(Photo=img))

    pdf.pages[0].Resources = pikepdf.Dictionary(XObject=pikepdf.Dictionary(F0=form))
    pdf.pages[0].Contents = pdf.make_stream(b"q 1 0 0 1 78 78 cm /F0 Do Q")
    pdf.save(path)
    return path


def build_healthy_optimal(path: Path) -> Path:
    """PDF containing already-optimal JPEG (low bpp <= 2.2) and JP2 at <= 350 DPI."""
    arr = _make_photo_array(800, 800, seed=3)
    jpg_buf = io.BytesIO()
    Image.fromarray(arr).save(jpg_buf, format="JPEG", quality=75)  # healthy ~0.9-1.5 bpp
    jp2_buf = io.BytesIO()
    Image.fromarray(arr).save(
        jp2_buf, format="JPEG2000", no_jp2=False, irreversible=True, quality_mode="dB", quality_layers=[42.0]
    )

    pdf = pikepdf.Pdf.new()
    pdf.add_blank_page(page_size=(600, 300))

    s1 = pikepdf.Stream(pdf, jpg_buf.getvalue())
    s1["/Type"] = pikepdf.Name.XObject
    s1["/Subtype"] = pikepdf.Name.Image
    s1["/Width"] = 800
    s1["/Height"] = 800
    s1["/ColorSpace"] = pikepdf.Name.DeviceRGB
    s1["/BitsPerComponent"] = 8
    s1["/Filter"] = pikepdf.Name.DCTDecode

    s2 = pikepdf.Stream(pdf, jp2_buf.getvalue())
    s2["/Type"] = pikepdf.Name.XObject
    s2["/Subtype"] = pikepdf.Name.Image
    s2["/Width"] = 800
    s2["/Height"] = 800
    s2["/ColorSpace"] = pikepdf.Name.DeviceRGB
    s2["/BitsPerComponent"] = 8
    s2["/Filter"] = pikepdf.Name.JPXDecode

    pdf.pages[0].Resources = pikepdf.Dictionary(XObject=pikepdf.Dictionary(J1=s1, J2=s2))
    pdf.pages[0].Contents = pdf.make_stream(
        b"q 240 0 0 240 30 30 cm /J1 Do Q\n"
        b"q 240 0 0 240 320 30 cm /J2 Do Q\n"
    )
    pdf.save(path, compress_streams=True, object_stream_mode=pikepdf.ObjectStreamMode.generate)
    return path


def build_cad_vectors_bloat(path: Path) -> Path:
    """Vector drawing with 7-decimal coordinates, off-CropBox paths, PieceInfo, Thumb, XMP."""
    pdf = pikepdf.Pdf.new()
    pdf.add_blank_page(page_size=(400, 400))
    page = pdf.pages[0]
    page["/CropBox"] = pikepdf.Array([0, 0, 400, 400])

    # Build bloated vector stream: on-page geometry + many off-page paths + excess precision
    lines = ["q 0.1234567 0.2345678 0.3456789 rg 1.5000000 w"]
    for i in range(40):
        x = 20.1234567 + i * 8.1234567
        y = 30.7654321 + (i % 5) * 20.1111111
        lines.append(f"{x:.7f} {y:.7f} m {x + 50.1234567:.7f} {y + 40.7654321:.7f} l S")
    # Off-page paths completely outside [0, 0, 400, 400]
    for j in range(60):
        ox = 1200.123456 + j * 15.0
        oy = 900.654321 + j * 10.0
        lines.append(f"{ox:.6f} {oy:.6f} 40.000000 40.000000 re f")
    lines.append("Q")
    stream_bytes = ("\n".join(lines)).encode("ascii")
    # Wrap content stream in ASCII85Decode + FlateDecode (no compression -> ascii bloat)
    a85 = base64.a85encode(stream_bytes) + b"~>"
    cs = pikepdf.Stream(pdf, a85)
    cs["/Filter"] = pikepdf.Name.ASCII85Decode
    page["/Contents"] = cs

    # Add /PieceInfo, /Thumb, and bloated /Metadata XMP
    pdf.Root["/PieceInfo"] = pikepdf.Dictionary(
        Illustrator=pikepdf.Dictionary(Private=pdf.make_stream(b"APP_STATE" * 500))
    )
    page["/PieceInfo"] = pikepdf.Dictionary(InDesign=pikepdf.String("unused-state" * 100))
    thumb = pikepdf.Stream(pdf, b"\x80" * 4096)
    thumb["/Width"] = 64
    thumb["/Height"] = 64
    thumb["/ColorSpace"] = pikepdf.Name.DeviceGray
    thumb["/BitsPerComponent"] = 8
    page["/Thumb"] = thumb
    xmp = (
        b"<?xpacket begin='\xef\xbb\xbf' id='W5M0MpCehiHzreSzNTczkc9d'?>"
        b"<x:xmpmeta xmlns:x='adobe:ns:meta/'>"
        b"<rdf:RDF xmlns:rdf='http://www.w3.org/1999/02/22-rdf-syntax-ns#'>"
        b"<rdf:Description rdf:about='' xmlns:dc='http://purl.org/dc/elements/1.1/'>"
        b"<dc:description><rdf:Alt><rdf:li xml:lang='x-default'>"
        + (b"Illustrator Metadata Bloat " * 250)
        + b"</rdf:li></rdf:Alt></dc:description>"
        b"</rdf:Description></rdf:RDF></x:xmpmeta><?xpacket end='w'?>"
    )
    meta_stream = pdf.make_stream(xmp)
    meta_stream["/Type"] = pikepdf.Name.Metadata
    meta_stream["/Subtype"] = pikepdf.Name.XML
    pdf.Root["/Metadata"] = meta_stream

    pdf.save(path, compress_streams=False)
    return path


def build_legacy_codecs(path: Path) -> Path:
    """PDF using /CCITTFaxDecode, /LZWDecode, /RunLengthDecode, and /ASCIIHexDecode+/FlateDecode."""
    pdf = pikepdf.Pdf.new()
    pdf.add_blank_page(page_size=(500, 500))

    # 1. CCITT Group 4 1-bit scan
    mono_im = _make_monochrome_scan_image(400, 400).convert("1")
    g4 = _extract_tiff_group4(mono_im)
    s_cc = pikepdf.Stream(pdf, g4)
    s_cc["/Type"] = pikepdf.Name.XObject
    s_cc["/Subtype"] = pikepdf.Name.Image
    s_cc["/Width"] = 400
    s_cc["/Height"] = 400
    s_cc["/ColorSpace"] = pikepdf.Name.DeviceGray
    s_cc["/BitsPerComponent"] = 1
    s_cc["/Filter"] = pikepdf.Name.CCITTFaxDecode
    s_cc["/DecodeParms"] = pikepdf.Dictionary(K=-1, Columns=400, Rows=400)

    # 2. LZWDecode UI diagram
    ui_arr = _make_ui_diagram(128, 128)
    lzw_bytes = _lzw_compress(ui_arr.tobytes())
    s_lzw = pikepdf.Stream(pdf, lzw_bytes)
    s_lzw["/Type"] = pikepdf.Name.XObject
    s_lzw["/Subtype"] = pikepdf.Name.Image
    s_lzw["/Width"] = 128
    s_lzw["/Height"] = 128
    s_lzw["/ColorSpace"] = pikepdf.Name.DeviceRGB
    s_lzw["/BitsPerComponent"] = 8
    s_lzw["/Filter"] = pikepdf.Name.LZWDecode

    # 3. RunLengthDecode graphic
    rle_arr = np.zeros((128, 128, 3), dtype=np.uint8)
    rle_arr[:64, :, :] = [20, 120, 220]
    rle_arr[64:, :, :] = [240, 200, 40]
    rle_bytes = _rle_compress(rle_arr.tobytes())
    s_rle = pikepdf.Stream(pdf, rle_bytes)
    s_rle["/Type"] = pikepdf.Name.XObject
    s_rle["/Subtype"] = pikepdf.Name.Image
    s_rle["/Width"] = 128
    s_rle["/Height"] = 128
    s_rle["/ColorSpace"] = pikepdf.Name.DeviceRGB
    s_rle["/BitsPerComponent"] = 8
    s_rle["/Filter"] = pikepdf.Name.RunLengthDecode

    # 4. ASCIIHexDecode + FlateDecode wrapped photo
    ph = _make_photo_array(128, 128, seed=21)
    hex_flate = binascii.hexlify(zlib.compress(ph.tobytes())) + b">"
    s_hex = pikepdf.Stream(pdf, hex_flate)
    s_hex["/Type"] = pikepdf.Name.XObject
    s_hex["/Subtype"] = pikepdf.Name.Image
    s_hex["/Width"] = 128
    s_hex["/Height"] = 128
    s_hex["/ColorSpace"] = pikepdf.Name.DeviceRGB
    s_hex["/BitsPerComponent"] = 8
    s_hex["/Filter"] = pikepdf.Array([pikepdf.Name.ASCIIHexDecode, pikepdf.Name.FlateDecode])

    pdf.pages[0].Resources = pikepdf.Dictionary(
        XObject=pikepdf.Dictionary(Cc=s_cc, Lzw=s_lzw, Rle=s_rle, Hex=s_hex)
    )
    pdf.pages[0].Contents = pdf.make_stream(
        b"q 200 0 0 200 20 260 cm /Cc Do Q\n"
        b"q 160 0 0 160 260 280 cm /Lzw Do Q\n"
        b"q 160 0 0 160 20 40 cm /Rle Do Q\n"
        b"q 160 0 0 160 260 40 cm /Hex Do Q\n"
    )
    pdf.save(path, compress_streams=False)
    return path


def build_duplicates_and_icc(path: Path) -> Path:
    """Multi-page PDF with duplicate images & bloated standard sRGB ICC profiles."""
    # Create a bloated sRGB ICC profile by padding benign unused private tag / larger profile
    base_icc = bytearray(ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes())
    # Pad ICC profile cleanly? Instead build a valid bloated sRGB copy with extra padding or repeat multiple copies
    # Wait: keep valid ICC bytes + duplicate copies across 3 pages! Or use Windows sRGB Color Space Profile.icm if available
    win_srgb = Path(r"C:\Windows\System32\spool\drivers\color\sRGB Color Space Profile.icm")
    if win_srgb.is_file():
        bloated_icc = win_srgb.read_bytes()
    else:
        bloated_icc = bytes(base_icc)

    arr = _make_photo_array(256, 256, seed=9)
    pdf = pikepdf.Pdf.new()
    for p_idx in range(3):
        pdf.add_blank_page(page_size=(300, 300))
        icc_stream = pdf.make_stream(bloated_icc)
        icc_stream["/N"] = 3
        cs = pikepdf.Array([pikepdf.Name.ICCBased, icc_stream])
        im = pikepdf.Stream(pdf, zlib.compress(arr.tobytes(), level=1))
        im["/Type"] = pikepdf.Name.XObject
        im["/Subtype"] = pikepdf.Name.Image
        im["/Width"] = 256
        im["/Height"] = 256
        im["/ColorSpace"] = cs
        im["/BitsPerComponent"] = 8
        im["/Filter"] = pikepdf.Name.FlateDecode
        pdf.pages[p_idx].Resources = pikepdf.Dictionary(XObject=pikepdf.Dictionary(Im0=im))
        pdf.pages[p_idx].Contents = pdf.make_stream(b"q 200 0 0 200 50 50 cm /Im0 Do Q")

    pdf.save(path, compress_streams=False)
    return path


def build_embedded_font_doc(path: Path) -> Path:
    """Create PDF with a full embedded TrueType font via PyMuPDF using only a few glyphs."""
    import pymupdf

    doc = pymupdf.open()
    page = doc.new_page(width=400, height=200)
    arial = Path(r"C:\Windows\Fonts\arial.ttf")
    if arial.is_file():
        page.insert_font(fontname="F0", fontfile=str(arial))
        page.insert_text((40, 80), "SurgiPDF Font Subsetting Test 2026!", fontname="F0", fontsize=18)
        page.insert_text((40, 120), "ABC 123", fontname="F0", fontsize=14)
    else:
        page.insert_text((40, 80), "SurgiPDF Font Test 2026!", fontsize=18)
    # Save WITHOUT subsetting fonts so the full ~1MB TTF is embedded
    doc.save(path, deflate=True, clean=False)
    doc.close()
    return path


def build_mixed_mrc_scan(path: Path) -> Path:
    """Full-page 200 DPI scan combining photo background + crisp dark text strokes."""
    w, h = 800, 1000
    bg = _make_photo_array(w, h, seed=55)
    im = Image.fromarray(bg)
    draw = ImageDraw.Draw(im)
    font = _load_scan_font(size=24)
    # Draw crisp dark text & borders across top and bottom
    draw.rectangle([40, 40, w - 40, h - 40], outline=(10, 10, 10), width=4)
    for y in range(70, 320, 48):
        draw.text((65, y), "SURGIPDF MRC MIXED TEXT AND PHOTO", fill=(8, 8, 8), font=font)
    for y in range(720, 920, 48):
        draw.text((65, y), "CRISP JBIG2 OVER SMOOTH JPX PHOTO", fill=(10, 10, 10), font=font)
    arr = np.array(im, dtype=np.uint8)

    pdf = pikepdf.Pdf.new()
    pdf.add_blank_page(page_size=(288, 360))  # 4x5 inches => 200 DPI
    st = _embed_rgb_flate(pdf, arr, use_zlib=True)
    pdf.pages[0].Resources = pikepdf.Dictionary(XObject=pikepdf.Dictionary(PageScan=st))
    pdf.pages[0].Contents = pdf.make_stream(b"q 288 0 0 360 0 0 cm /PageScan Do Q")
    pdf.save(path, compress_streams=False)
    return path


def generate_all_fixtures(
    out_dir: Path | None = None, overwrite: bool = False
) -> dict[str, Path]:
    target = out_dir or SOURCE_PDFS_DIR
    target.mkdir(parents=True, exist_ok=True)
    builders = {
        "false_rgb_scan": (target / "false_rgb_scan.pdf", build_false_rgb_scan),
        "ui_diagram_flat": (target / "ui_diagram_flat.pdf", build_ui_diagram_flat),
        "transparent_smask": (target / "transparent_smask.pdf", build_transparent_smask),
        "oversampled_photo": (target / "oversampled_photo.pdf", build_oversampled_photo),
        "healthy_optimal": (target / "healthy_optimal.pdf", build_healthy_optimal),
        "cad_vectors_bloat": (target / "cad_vectors_bloat.pdf", build_cad_vectors_bloat),
        "legacy_codecs": (target / "legacy_codecs.pdf", build_legacy_codecs),
        "duplicates_and_icc": (target / "duplicates_and_icc.pdf", build_duplicates_and_icc),
        "embedded_font_doc": (target / "embedded_font_doc.pdf", build_embedded_font_doc),
        "mixed_mrc_scan": (target / "mixed_mrc_scan.pdf", build_mixed_mrc_scan),
    }
    return {
        name: (fn(p) if (overwrite or not p.exists()) else p)
        for name, (p, fn) in builders.items()
    }


if __name__ == "__main__":
    paths = generate_all_fixtures()
    for name, p in paths.items():
        print(f"{name}: {p} ({p.stat().st_size} bytes)")
