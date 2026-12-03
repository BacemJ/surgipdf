"""OpenJPEG / Pillow JPEG 2000 (JPXDecode) codec with PSNR & MS-SSIM verification."""

from __future__ import annotations

import io

import numpy as np
from PIL import Image

from surgipdf.codecs.base import CodecAdapter, CodecResult
from surgipdf.metrics import compute_ms_ssim, compute_psnr_db


class JP2Codec(CodecAdapter):
    """Visually lossless JPEG 2000 encoder enforcing PSNR & MS-SSIM targets."""

    name = "jp2"
    pdf_filter = "/JPXDecode"

    def __init__(
        self,
        target_psnr_db: float = 42.0,
        target_ms_ssim: float = 0.995,
        verify_quality: bool = True,
    ) -> None:
        self.target_psnr_db = target_psnr_db
        self.target_ms_ssim = target_ms_ssim
        self.verify_quality = verify_quality

    @classmethod
    def is_available(cls) -> bool:
        return "JPEG2000" in Image.SAVE

    @staticmethod
    def encode_at_db(pixels: np.ndarray, db: float) -> bytes:
        """Encode uint8 (H, W[, 3]) at one OpenJPEG PSNR target (dB) and return the JP2 bytes."""
        mode = "L" if pixels.ndim == 2 else "RGB"
        buf = io.BytesIO()
        Image.fromarray(pixels.astype(np.uint8), mode=mode).save(
            buf,
            format="JPEG2000",
            no_jp2=False,
            irreversible=True,
            quality_mode="dB",
            quality_layers=[float(db)],
        )
        return buf.getvalue()

    def search_min_bytes(
        self,
        pixels: np.ndarray,
        accept,
        lo_db: float = 34.0,
        hi_db: float = 66.0,
        tol_db: float = 0.5,
    ) -> tuple[bytes, float] | None:
        """Bisect the OpenJPEG dB target for the SMALLEST stream whose decoded result passes `accept`.

        `accept(decoded_uint8)` is a caller-supplied closed-loop gate (e.g. page-level PSNR/MS-SSIM
        of the final composite). Returns (jp2_bytes, db) or None if even `hi_db` fails. Replaces the
        fixed +1/+3.5/+6.5/+9.5 dB ladder, which overshoots by several dB and wastes bytes.
        """
        mode = "L" if pixels.ndim == 2 else "RGB"

        def _try(db: float) -> tuple[bytes, bool]:
            data = self.encode_at_db(pixels, db)
            decoded = np.array(Image.open(io.BytesIO(data)).convert(mode))
            return data, bool(accept(decoded))

        best_data, ok = _try(hi_db)
        if not ok:
            return None
        best_db = hi_db
        lo, hi = lo_db, hi_db
        while hi - lo > tol_db:
            mid = 0.5 * (lo + hi)
            data, ok = _try(mid)
            if ok:
                best_data, best_db, hi = data, mid, mid
            else:
                lo = mid
        return best_data, best_db

    def encode(
        self,
        pixels: np.ndarray,
        lossless: bool = False,
        target_psnr_db: float | None = None,
    ) -> CodecResult:
        """Encode uint8 (H, W) or (H, W, 3) array as JP2 container stream."""
        if pixels.ndim == 3 and pixels.shape[2] == 1:
            pixels = pixels[:, :, 0]
        if pixels.ndim == 2:
            mode = "L"
            cs = "/DeviceGray"
        elif pixels.ndim == 3 and pixels.shape[2] == 3:
            mode = "RGB"
            cs = "/DeviceRGB"
        else:
            raise ValueError(f"Unsupported image shape for JP2Codec: {pixels.shape}")

        h, w = pixels.shape[:2]
        im = Image.fromarray(pixels.astype(np.uint8), mode=mode)
        psnr_goal = self.target_psnr_db if target_psnr_db is None else target_psnr_db
        ssim_goal = self.target_ms_ssim

        if lossless:
            buf = io.BytesIO()
            im.save(buf, format="JPEG2000", no_jp2=False, irreversible=False)
            return CodecResult(
                data=buf.getvalue(),
                pdf_filter=self.pdf_filter,
                bits_per_component=8,
                color_space=cs,
                width=w,
                height=h,
                lossless=True,
                codec_name="jp2-lossless",
            )

        # Step up OpenJPEG target dB if smooth gradients drop MS-SSIM below floor
        candidates = [psnr_goal + 1.0, psnr_goal + 3.5, psnr_goal + 6.5, psnr_goal + 9.5]
        best_bytes = b""
        for q_db in candidates:
            buf = io.BytesIO()
            im.save(
                buf,
                format="JPEG2000",
                no_jp2=False,
                irreversible=True,
                quality_mode="dB",
                quality_layers=[float(q_db)],
            )
            best_bytes = buf.getvalue()
            if not self.verify_quality:
                break
            decoded = np.array(Image.open(io.BytesIO(best_bytes)).convert(mode))
            actual_psnr = compute_psnr_db(pixels, decoded)
            if actual_psnr < psnr_goal - 0.1:
                continue
            actual_ssim = compute_ms_ssim(pixels, decoded)
            if actual_ssim >= ssim_goal:
                break

        return CodecResult(
            data=best_bytes,
            pdf_filter=self.pdf_filter,
            bits_per_component=8,
            color_space=cs,
            width=w,
            height=h,
            lossless=False,
            codec_name="jp2-97",
            notes=f"target_psnr={psnr_goal:.1f}dB,ms_ssim>={ssim_goal:.3f}",
        )
