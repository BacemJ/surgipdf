"""Benchmark SurgiPDF vs. Ghostscript, QPDF (via pikepdf), and OCRmyPDF across test corpus."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np
import pikepdf
import pymupdf

from surgipdf.config import CompressionConfig, QualityProfile
from surgipdf.metrics import compute_ms_ssim, compute_psnr_db
from surgipdf.pipeline import compress_pdf
from tests.fixtures.generator import SOURCE_PDFS_DIR, generate_all_fixtures

TESTS_DIR = _ROOT / "tests"
SURGIPDF_BALANCED_DIR = TESTS_DIR / "surgipdf_balanced"
SURGIPDF_MAX_DIR = TESTS_DIR / "surgipdf_max"
QPDF_DIR = TESTS_DIR / "qpdf"
GOSTSCRIPT_DIR = TESTS_DIR / "gostscript"


def _find_ghostscript() -> str | None:
    for name in ("gswin64c", "gswin32c", "gs"):
        found = shutil.which(name)
        if found:
            return found
    default_win = Path(r"C:\Program Files\gs\gs10.08.0\bin\gswin64c.exe")
    if default_win.is_file():
        return str(default_win)
    return None


def _eval_visual(ref_pdf: Path, cand_pdf: Path, dpi: int = 150) -> tuple[float, float]:
    d1 = pymupdf.open(ref_pdf)
    d2 = pymupdf.open(cand_pdf)
    try:
        scores: list[float] = []
        psnrs: list[float] = []
        for i in range(min(len(d1), len(d2))):
            p1 = d1[i].get_pixmap(dpi=dpi, alpha=False)
            p2 = d2[i].get_pixmap(dpi=dpi, alpha=False)
            a1 = np.frombuffer(p1.samples, dtype=np.uint8).reshape(p1.height, p1.width, p1.n)
            a2 = np.frombuffer(p2.samples, dtype=np.uint8).reshape(p2.height, p2.width, p2.n)
            mh, mw = min(a1.shape[0], a2.shape[0]), min(a1.shape[1], a2.shape[1])
            scores.append(compute_ms_ssim(a1[:mh, :mw], a2[:mh, :mw]))
            psnrs.append(compute_psnr_db(a1[:mh, :mw], a2[:mh, :mw]))
        return min(scores), min(psnrs)
    finally:
        d1.close()
        d2.close()


def _run_qpdf_baseline(src: Path, dst: Path) -> float:
    t0 = time.perf_counter()
    with pikepdf.open(src) as pdf:
        pdf.save(
            dst,
            compress_streams=True,
            recompress_flate=True,
            object_stream_mode=pikepdf.ObjectStreamMode.generate,
        )
    return (time.perf_counter() - t0) * 1000.0


def _run_ghostscript(gs_exe: str, src: Path, dst: Path, preset: str = "/ebook") -> float | None:
    t0 = time.perf_counter()
    proc = subprocess.run(
        [
            gs_exe,
            "-sDEVICE=pdfwrite",
            "-dCompatibilityLevel=1.5",
            f"-dPDFSETTINGS={preset}",
            "-dNOPAUSE",
            "-dQUIET",
            "-dBATCH",
            f"-sOutputFile={dst}",
            str(src),
        ],
        capture_output=True,
        timeout=60,
    )
    if proc.returncode != 0 or not dst.is_file():
        return None
    return (time.perf_counter() - t0) * 1000.0


def _run_ocrmypdf(exe: str, src: Path, dst: Path) -> float | None:
    t0 = time.perf_counter()
    proc = subprocess.run(
        [exe, "--optimize", "3", "--skip-text", "--output-type", "pdf", str(src), str(dst)],
        capture_output=True,
        timeout=90,
    )
    if proc.returncode != 0 or not dst.is_file():
        return None
    return (time.perf_counter() - t0) * 1000.0


def run_corpus_benchmark(corpus_dir: Path | None = None) -> list[dict[str, Any]]:
    """Run benchmark across all sourcePDFs and persist engine outputs under tests/."""
    if corpus_dir is None:
        generate_all_fixtures(SOURCE_PDFS_DIR, overwrite=False)
        pdfs = sorted(SOURCE_PDFS_DIR.glob("*.pdf"))
    else:
        pdfs = sorted(corpus_dir.glob("*.pdf"))

    for d in (SURGIPDF_BALANCED_DIR, SURGIPDF_MAX_DIR, QPDF_DIR, GOSTSCRIPT_DIR):
        d.mkdir(parents=True, exist_ok=True)

    gs_exe = _find_ghostscript()
    ocr_exe = shutil.which("ocrmypdf")

    rows: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        for src in pdfs:
            in_size = src.stat().st_size
            entry: dict[str, Any] = {"name": src.name, "input_bytes": in_size, "engines": {}}

            # SurgiPDF balanced & max
            out_dirs = {
                QualityProfile.BALANCED: SURGIPDF_BALANCED_DIR,
                QualityProfile.MAX: SURGIPDF_MAX_DIR,
            }
            for prof in (QualityProfile.BALANCED, QualityProfile.MAX):
                out_p = out_dirs[prof] / src.name
                tel = compress_pdf(src, out_p, CompressionConfig.from_profile(prof))
                ms_ssim, psnr = _eval_visual(src, out_p)
                entry["engines"][f"surgipdf-{prof.value}"] = {
                    "bytes": out_p.stat().st_size,
                    "savings_pct": round((1.0 - out_p.stat().st_size / in_size) * 100.0, 1),
                    "ms": round(tel.total_duration_ms, 1),
                    "ms_ssim": round(ms_ssim, 5),
                    "psnr_db": round(psnr, 2) if np.isfinite(psnr) else "inf",
                }

            # QPDF / pikepdf baseline
            qpdf_out = QPDF_DIR / src.name
            q_ms = _run_qpdf_baseline(src, qpdf_out)
            q_sz = qpdf_out.stat().st_size
            q_ssim, q_psnr = _eval_visual(src, qpdf_out)
            entry["engines"]["qpdf"] = {
                "bytes": q_sz,
                "savings_pct": round((1.0 - q_sz / in_size) * 100.0, 1),
                "ms": round(q_ms, 1),
                "ms_ssim": round(q_ssim, 5),
                "psnr_db": round(q_psnr, 2) if np.isfinite(q_psnr) else "inf",
            }

            # Ghostscript (/printer = 300dpi)
            if gs_exe:
                gs_out = GOSTSCRIPT_DIR / src.name
                gs_ms = _run_ghostscript(gs_exe, src, gs_out, preset="/printer")
                if gs_ms is not None:
                    gs_sz = gs_out.stat().st_size
                    gs_ssim, gs_psnr = _eval_visual(src, gs_out)
                    entry["engines"]["ghostscript-printer"] = {
                        "bytes": gs_sz,
                        "savings_pct": round((1.0 - gs_sz / in_size) * 100.0, 1),
                        "ms": round(gs_ms, 1),
                        "ms_ssim": round(gs_ssim, 5),
                        "psnr_db": round(gs_psnr, 2) if np.isfinite(gs_psnr) else "inf",
                    }

            # OCRmyPDF --optimize 3 (if installed)
            if ocr_exe:
                ocr_out = tmp / f"{src.stem}_ocr.pdf"
                ocr_ms = _run_ocrmypdf(ocr_exe, src, ocr_out)
                if ocr_ms is not None:
                    ocr_sz = ocr_out.stat().st_size
                    o_ssim, o_psnr = _eval_visual(src, ocr_out)
                    entry["engines"]["ocrmypdf-opt3"] = {
                        "bytes": ocr_sz,
                        "savings_pct": round((1.0 - ocr_sz / in_size) * 100.0, 1),
                        "ms": round(ocr_ms, 1),
                        "ms_ssim": round(o_ssim, 5),
                        "psnr_db": round(o_psnr, 2) if np.isfinite(o_psnr) else "inf",
                    }

            rows.append(entry)
    return rows


def _fmt_eng(info: dict[str, Any] | None) -> str:
    if not info:
        return "N/A"
    psnr = "inf" if info["psnr_db"] == "inf" else f"{info['psnr_db']:.1f}dB"
    return f"{info['bytes']/1024:.1f}K ({info['savings_pct']:.1f}%, {psnr}, {info['ms_ssim']:.4f})"


def main() -> None:
    rows = run_corpus_benchmark()
    print(
        f"{'Fixture':<24} {'Input':>8} | "
        f"{'SurgiPDF(bal)':<28} | {'SurgiPDF(max)':<28} | "
        f"{'QPDF':<28} | {'GS(/printer)':<28}"
    )
    print("-" * 155)
    for r in rows:
        in_kb = r["input_bytes"] / 1024.0
        e = r["engines"]
        print(
            f"{r['name']:<24} {in_kb:>6.1f}K | "
            f"{_fmt_eng(e.get('surgipdf-balanced')):<28} | "
            f"{_fmt_eng(e.get('surgipdf-max')):<28} | "
            f"{_fmt_eng(e.get('qpdf')):<28} | "
            f"{_fmt_eng(e.get('ghostscript-printer')):<28}"
        )
    print("\nDetailed JSON:")
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()

