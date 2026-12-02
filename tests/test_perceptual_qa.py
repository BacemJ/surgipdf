"""Perceptual QA suite: renders pages at 300 DPI via MuPDF & enforces MS-SSIM / PSNR / Ghostscript."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pymupdf
import pytest

from surgipdf.config import CompressionConfig, QualityProfile
from surgipdf.metrics import compute_ms_ssim, compute_psnr_db
from surgipdf.pipeline import compress_pdf
from tests.fixtures.generator import FIXTURES_DIR, generate_all_fixtures


@pytest.fixture(scope="session", autouse=True)
def ensure_fixtures() -> dict[str, Path]:
    return generate_all_fixtures(FIXTURES_DIR)


def _render_pages_300dpi(pdf_path: Path) -> list[np.ndarray]:
    doc = pymupdf.open(pdf_path)
    pages: list[np.ndarray] = []
    try:
        for page in doc:
            pix = page.get_pixmap(dpi=300, alpha=False)
            arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
                pix.height, pix.width, pix.n
            )
            pages.append(arr.copy())
    finally:
        doc.close()
    return pages


def _find_ghostscript() -> str | None:
    for name in ("gswin64c", "gswin32c", "gs"):
        found = shutil.which(name)
        if found:
            return found
    default_win = Path(r"C:\Program Files\gs\gs10.08.0\bin\gswin64c.exe")
    if default_win.is_file():
        return str(default_win)
    return None


@pytest.mark.parametrize(
    "fixture_name,min_ms_ssim,min_psnr,exact_pixels",
    [
        ("ui_diagram_flat", 0.9999, 999.0, True),
        ("transparent_smask", 0.995, 41.5, False),
        ("oversampled_photo", 0.995, 42.0, False),
        ("healthy_optimal", 0.9999, 999.0, True),
        ("cad_vectors_bloat", 0.999, 45.0, False),
        ("legacy_codecs", 0.995, 42.0, False),
        ("duplicates_and_icc", 0.995, 42.0, False),
        ("embedded_font_doc", 0.9999, 999.0, True),
        ("false_rgb_scan", 0.995, 25.0, False),
    ],
)
def test_perceptual_qa_300dpi(
    tmp_path: Path,
    fixture_name: str,
    min_ms_ssim: float,
    min_psnr: float,
    exact_pixels: bool,
) -> None:
    """Render every page at 300 DPI via MuPDF and verify MS-SSIM, PSNR, or pixel exactness."""
    src = FIXTURES_DIR / f"{fixture_name}.pdf"
    dst = tmp_path / f"{fixture_name}_compressed.pdf"
    compress_pdf(src, dst, config=CompressionConfig.from_profile(QualityProfile.BALANCED))

    pages_in = _render_pages_300dpi(src)
    pages_out = _render_pages_300dpi(dst)
    assert len(pages_in) == len(pages_out)

    for p_in, p_out in zip(pages_in, pages_out):
        assert p_in.shape == p_out.shape
        score = compute_ms_ssim(p_in, p_out)
        psnr = compute_psnr_db(p_in, p_out)
        assert score >= min_ms_ssim, f"{fixture_name} MS-SSIM={score:.5f} < {min_ms_ssim}"
        if exact_pixels:
            assert np.array_equal(p_in, p_out), (
                f"{fixture_name} expected 100% pixel-exactness; max_diff={np.max(np.abs(p_in.astype(int) - p_out.astype(int)))}"
            )
        else:
            assert psnr >= min_psnr, f"{fixture_name} PSNR={psnr:.2f} < {min_psnr}"


def test_mrc_perceptual_qa_300dpi(tmp_path: Path) -> None:
    """Verify MRC mode meets MS-SSIM >= 0.995 at 300 DPI on mixed text+photo page."""
    src = FIXTURES_DIR / "mixed_mrc_scan.pdf"
    dst = tmp_path / "mixed_mrc_out.pdf"
    cfg = CompressionConfig.from_profile(QualityProfile.BALANCED, enable_mrc=True)
    compress_pdf(src, dst, config=cfg)

    pages_in = _render_pages_300dpi(src)
    pages_out = _render_pages_300dpi(dst)
    score = compute_ms_ssim(pages_in[0], pages_out[0])
    assert score >= 0.995, f"MRC MS-SSIM={score:.5f} < 0.995"


def test_ghostscript_renders_all_outputs_cleanly(tmp_path: Path) -> None:
    """Validate SurgiPDF outputs render in Ghostscript with zero errors."""
    gs = _find_ghostscript()
    if gs is None:
        pytest.skip("Ghostscript not installed")

    for name in ("false_rgb_scan", "ui_diagram_flat", "transparent_smask", "legacy_codecs", "cad_vectors_bloat"):
        src = FIXTURES_DIR / f"{name}.pdf"
        dst = tmp_path / f"{name}_gs.pdf"
        compress_pdf(src, dst)
        proc = subprocess.run(
            [gs, "-dSAFER", "-dBATCH", "-dNOPAUSE", "-sDEVICE=nullpage", str(dst)],
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert proc.returncode == 0, f"Ghostscript failed on {name}: {proc.stderr}"
        assert "error" not in proc.stderr.lower(), f"Ghostscript warning/error on {name}: {proc.stderr}"

