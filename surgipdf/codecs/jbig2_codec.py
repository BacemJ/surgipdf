"""ITU-T T.88 JBIG2 codec backend (jbig2enc CLI + built-in MQ/MMR encoder)."""

from __future__ import annotations

import io
import os
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from PIL import Image

from surgipdf.codecs.base import CodecAdapter, CodecResult

# ITU-T T.88 Table E.1 MQ Probability Estimation State Machine (47 states):
# (Qe, NMPS, NLPS, SWITCH)
_MQ_STATES: tuple[tuple[int, int, int, int], ...] = (
    (0x5601, 1, 1, 1), (0x3401, 2, 6, 0), (0x1801, 3, 9, 0), (0x0AC1, 4, 12, 0),
    (0x0521, 5, 29, 0), (0x0221, 38, 33, 0), (0x5601, 7, 6, 1), (0x5401, 8, 14, 0),
    (0x4801, 9, 14, 0), (0x3801, 10, 14, 0), (0x3001, 11, 17, 0), (0x2401, 12, 18, 0),
    (0x1C01, 13, 20, 0), (0x1601, 29, 21, 0), (0x5601, 15, 14, 1), (0x5401, 16, 14, 0),
    (0x5101, 17, 15, 0), (0x4801, 18, 16, 0), (0x3801, 19, 17, 0), (0x3401, 20, 18, 0),
    (0x3001, 21, 19, 0), (0x2801, 22, 19, 0), (0x2401, 23, 20, 0), (0x2201, 24, 21, 0),
    (0x1C01, 25, 22, 0), (0x1801, 26, 23, 0), (0x1601, 27, 24, 0), (0x1401, 28, 25, 0),
    (0x1201, 29, 26, 0), (0x1101, 30, 27, 0), (0x0AC1, 31, 28, 0), (0x09C1, 32, 29, 0),
    (0x08A1, 33, 30, 0), (0x0521, 34, 31, 0), (0x0441, 35, 32, 0), (0x02A1, 36, 33, 0),
    (0x0221, 37, 34, 0), (0x0141, 38, 35, 0), (0x0111, 39, 36, 0), (0x0085, 40, 37, 0),
    (0x0049, 41, 38, 0), (0x0025, 42, 39, 0), (0x0015, 43, 40, 0), (0x0009, 44, 41, 0),
    (0x0005, 45, 42, 0), (0x0001, 45, 43, 0), (0x5601, 46, 46, 0),
)


class _MQEncoder:
    """ITU-T T.88 Annex E MQ arithmetic encoder."""

    def __init__(self, num_contexts: int) -> None:
        self.a = 0x8000
        self.c = 0
        self.ct = 12
        self.buf = bytearray([0])
        self.bp = 0
        self.ctx_idx = [0] * num_contexts
        self.ctx_mps = [0] * num_contexts

    def _byteout(self) -> None:
        b = self.buf[self.bp]
        if b == 0xFF:
            self.bp += 1
            self.buf.append(self.c >> 20)
            self.c &= 0xFFFFF
            self.ct = 7
            return
        if (self.c & 0x8000000) == 0:
            self.bp += 1
            self.buf.append((self.c >> 19) & 0xFF)
            self.c &= 0x7FFFF
            self.ct = 8
            return
        self.buf[self.bp] = b + 1
        if self.buf[self.bp] == 0xFF:
            self.c &= 0x7FFFFFF
            self.bp += 1
            self.buf.append(self.c >> 20)
            self.c &= 0xFFFFF
            self.ct = 7
        else:
            self.bp += 1
            self.buf.append((self.c >> 19) & 0xFF)
            self.c &= 0x7FFFF
            self.ct = 8

    def encode(self, cx: int, d: int) -> None:
        idx = self.ctx_idx[cx]
        mps = self.ctx_mps[cx]
        qe, nmps, nlps, sw = _MQ_STATES[idx]
        self.a -= qe
        if d == mps:
            if (self.a & 0x8000) == 0:
                if self.a < qe:
                    self.a = qe
                else:
                    self.c += qe
                self.ctx_idx[cx] = nmps
                while (self.a & 0x8000) == 0:
                    self.a <<= 1
                    self.c <<= 1
                    self.ct -= 1
                    if self.ct == 0:
                        self._byteout()
            else:
                self.c += qe
        else:
            if self.a < qe:
                self.c += qe
            else:
                self.a = qe
            if sw:
                self.ctx_mps[cx] = mps ^ 1
            self.ctx_idx[cx] = nlps
            while (self.a & 0x8000) == 0:
                self.a <<= 1
                self.c <<= 1
                self.ct -= 1
                if self.ct == 0:
                    self._byteout()

    def flush(self) -> bytes:
        tempc = self.c + self.a
        self.c |= 0xFFFF
        if self.c >= tempc:
            self.c -= 0x8000
        self.c <<= self.ct
        self._byteout()
        self.c <<= self.ct
        self._byteout()
        out = bytes(self.buf[1:])
        if out and out[-1] == 0xFF:
            out = out[:-1]
        return out + b"\xFF\xAC"


def binarize_grayscale(gray: np.ndarray) -> np.ndarray:
    """Convert grayscale uint8 image (H, W) into boolean mask (True = black/foreground)."""
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_RGB2GRAY)
    gmin = int(gray.min())
    gmax = int(gray.max())
    if gmin == gmax:
        return gray < 128
    # If already clean near-binary, avoid shifting threshold unnecessarily
    if np.all((gray < 32) | (gray > 223)):
        return gray < 128
    # Otsu thresholding for clean scans / documents
    thresh, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    return gray < thresh


def _extract_tiff_strip_bytes(pil_1bit: Image.Image) -> bytes:
    """Encode a 1-bit Pillow image with libtiff Group 4 (single strip) and extract T.6 MMR bytes."""
    buf = io.BytesIO()
    # Tag 278 (RowsPerStrip) = height forces a single strip with one trailing EOFB
    pil_1bit.save(buf, format="TIFF", compression="group4", tiffinfo={278: pil_1bit.height})
    raw = buf.getvalue()
    endian = "<" if raw[:2] == b"II" else ">"
    ifd_offset = struct.unpack(endian + "I", raw[4:8])[0]
    num_entries = struct.unpack(endian + "H", raw[ifd_offset : ifd_offset + 2])[0]
    strip_offsets: list[int] = []
    strip_counts: list[int] = []
    for i in range(num_entries):
        pos = ifd_offset + 2 + i * 12
        tag, typ, count, val_off = struct.unpack(endian + "HHII", raw[pos : pos + 12])
        val = (
            struct.unpack(endian + "H", raw[pos + 8 : pos + 10])[0]
            if (typ == 3 and count == 1)
            else val_off
        )
        if tag == 273:  # StripOffsets
            if count == 1:
                strip_offsets = [val]
            else:
                fmt = endian + ("H" * count if typ == 3 else "I" * count)
                strip_offsets = list(
                    struct.unpack(fmt, raw[val_off : val_off + struct.calcsize(fmt)])
                )
        elif tag == 279:  # StripByteCounts
            if count == 1:
                strip_counts = [val]
            else:
                fmt = endian + ("H" * count if typ == 3 else "I" * count)
                strip_counts = list(
                    struct.unpack(fmt, raw[val_off : val_off + struct.calcsize(fmt)])
                )
    return b"".join(raw[o : o + c] for o, c in zip(strip_offsets, strip_counts))


def _wrap_jbig2_segments(width: int, height: int, gen_data: bytes) -> bytes:
    """Wrap a Generic Region segment payload into headless PDF JBIG2 segments."""
    page_info = struct.pack(">IIIIBH", width, height, 0, 0, 0x01, 0)
    seg0 = struct.pack(">IBBB", 0, 48, 0, 1) + struct.pack(">I", len(page_info)) + page_info
    seg1 = struct.pack(">IBBB", 1, 38, 0, 1) + struct.pack(">I", len(gen_data)) + gen_data
    seg2 = struct.pack(">IBBB", 2, 49, 0, 1) + struct.pack(">I", 0)
    return seg0 + seg1 + seg2


def encode_jbig2_mmr(is_black: np.ndarray) -> bytes:
    """Encode boolean mask (True = black) using JBIG2 Generic Region MMR=1."""
    h, w = is_black.shape
    # TIFF miniswhite encodes 255 -> bit 0 (white in PDF DeviceGray after JBIG2Decode)
    # Wait: empirically verified with MuPDF + Ghostscript: passing 255 for is_black=True
    # maps decoded JBIG2 pixel -> DeviceGray 0 (black).
    pil_img = Image.fromarray(
        np.where(is_black, 255, 0).astype(np.uint8), mode="L"
    ).convert("1")
    mmr_data = _extract_tiff_strip_bytes(pil_img)
    gen_hdr = struct.pack(">IIIIBB", w, h, 0, 0, 0, 0x01)
    return _wrap_jbig2_segments(w, h, gen_hdr + mmr_data)


def encode_jbig2_mq(is_black: np.ndarray) -> bytes:
    """Encode boolean mask (True = black) using JBIG2 Generic Region MQ Template 2 + TPGDON."""
    h, w = is_black.shape
    bits = is_black.astype(np.uint8)
    mq = _MQEncoder(1024)
    pad = np.pad(bits, ((2, 0), (2, 2)), mode="constant", constant_values=0)
    ltp = 0
    for y in range(h):
        yp = y + 2
        rc = pad[yp].tolist()
        rm1 = pad[yp - 1].tolist()
        rm2 = pad[yp - 2].tolist()
        same = int(rc[2 : 2 + w] == rm1[2 : 2 + w])
        sltp = same ^ ltp
        ltp = same
        mq.encode(0x0E5, sltp)
        if ltp:
            continue
        for xp in range(2, 2 + w):
            cx = (
                (rm2[xp - 1] << 9)
                | (rm2[xp] << 8)
                | (rm2[xp + 1] << 7)
                | (rm1[xp - 2] << 6)
                | (rm1[xp - 1] << 5)
                | (rm1[xp] << 4)
                | (rm1[xp + 1] << 3)
                | (rm1[xp + 2] << 2)
                | (rc[xp - 2] << 1)
                | rc[xp - 1]
            )
            mq.encode(cx, rc[xp])
    # Template 2 (0x04) + TPGDON (0x08) = 0x0C; AT1 = (+2, -1)
    gen_hdr = struct.pack(">IIIIBBbb", w, h, 0, 0, 0, 0x0C, 2, -1)
    return _wrap_jbig2_segments(w, h, gen_hdr + mq.flush())


def _find_jbig2enc(explicit_path: str | None = None) -> str | None:
    if explicit_path and os.path.isfile(explicit_path):
        return explicit_path
    return shutil.which("jbig2") or shutil.which("jbig2enc")


def _encode_with_jbig2enc(is_black: np.ndarray, exe: str) -> bytes | None:
    """Invoke external jbig2enc (-p headless PDF mode) when installed."""
    # jbig2enc treats black=0 in PBM/PNG; save 8-bit L PNG where black=0, white=255
    img = Image.fromarray(np.where(is_black, 0, 255).astype(np.uint8), mode="L")
    with tempfile.TemporaryDirectory() as td:
        in_png = Path(td) / "input.png"
        out_base = Path(td) / "out"
        img.save(in_png, format="PNG")
        cmd = [exe, "-p", "-b", str(out_base), str(in_png)]
        proc = subprocess.run(cmd, capture_output=True, timeout=30)
        if proc.returncode != 0:
            return None
        page_file = Path(f"{out_base}.0000")
        if page_file.is_file():
            return page_file.read_bytes()
    return None


class JBIG2Codec(CodecAdapter):
    """JBIG2 encoder supporting external jbig2enc and built-in T.88 MQ/MMR codecs."""

    name = "jbig2"
    pdf_filter = "/JBIG2Decode"

    def __init__(
        self,
        mode: Literal["auto", "jbig2enc", "mq", "mmr"] = "auto",
        mq_pixel_limit: int = 600_000,
        jbig2enc_path: str | None = None,
    ) -> None:
        self.mode = mode
        self.mq_pixel_limit = mq_pixel_limit
        self.jbig2enc_path = jbig2enc_path

    @classmethod
    def is_available(cls) -> bool:
        return True

    def encode(self, is_black: np.ndarray, lossless: bool = True) -> CodecResult:
        """Encode a boolean (H, W) bitmap (True = black/foreground) to headless PDF JBIG2."""
        if is_black.dtype != bool:
            is_black = binarize_grayscale(is_black)
        h, w = is_black.shape
        pixels = h * w

        exe = _find_jbig2enc(self.jbig2enc_path)
        if self.mode in ("auto", "jbig2enc") and exe is not None:
            ext_bytes = _encode_with_jbig2enc(is_black, exe)
            if ext_bytes:
                return CodecResult(
                    data=ext_bytes,
                    pdf_filter=self.pdf_filter,
                    bits_per_component=1,
                    color_space="/DeviceGray",
                    width=w,
                    height=h,
                    lossless=lossless,
                    codec_name="jbig2enc",
                )

        if self.mode == "mmr":
            data = encode_jbig2_mmr(is_black)
            variant = "jbig2-mmr"
        elif self.mode == "mq":
            data = encode_jbig2_mq(is_black)
            variant = "jbig2-mq"
        else:
            # Auto: MMR is instant C speed; for small/medium images race MQ vs MMR
            mmr_data = encode_jbig2_mmr(is_black)
            if pixels <= self.mq_pixel_limit:
                mq_data = encode_jbig2_mq(is_black)
                if len(mq_data) < len(mmr_data):
                    data, variant = mq_data, "jbig2-mq"
                else:
                    data, variant = mmr_data, "jbig2-mmr"
            else:
                data, variant = mmr_data, "jbig2-mmr"

        return CodecResult(
            data=data,
            pdf_filter=self.pdf_filter,
            bits_per_component=1,
            color_space="/DeviceGray",
            width=w,
            height=h,
            lossless=lossless,
            codec_name=variant,
        )

