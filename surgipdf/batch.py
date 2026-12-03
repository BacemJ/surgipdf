"""Recursive batch compression and Explorer-safe path normalization for SurgiPDF."""

from __future__ import annotations

import concurrent.futures
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from surgipdf.config import CompressionConfig, QualityProfile
from surgipdf.pipeline import SurgiPDFPipeline

_KNOWN_SUFFIXES = ("-surgiPDF", ".surgipdf.tmp") + tuple(
    f"-surgiPDF-{p.value}" for p in QualityProfile
)


def normalize_explorer_path(raw_path: str | Path) -> Path:
    """Clean Windows Explorer %1 / %V argument (trailing whitespace/quotes/backslash quirks)."""
    cleaned = str(raw_path).strip().strip('"').strip()
    # Keep drive root like 'C:\\' intact, strip trailing slash on normal directories
    if len(cleaned) > 3 and cleaned.endswith(("\\", "/")):
        cleaned = cleaned.rstrip("\\/")
    return Path(cleaned)


def is_already_surgipdf_output(pdf_path: Path) -> bool:
    """Return True if filename stem already ends with a SurgiPDF output suffix."""
    stem_lower = pdf_path.stem.lower()
    return any(stem_lower.endswith(s.lower()) for s in _KNOWN_SUFFIXES)


def build_output_path(
    pdf_path: Path,
    profile: QualityProfile | str,
    suffix_template: str = "-surgiPDF-{profile}",
) -> Path:
    """Return sibling path `<stem>-surgiPDF-<profile>.pdf`."""
    prof = QualityProfile(profile).value
    suffix = suffix_template.format(profile=prof)
    return pdf_path.with_name(f"{pdf_path.stem}{suffix}.pdf")


def collect_pdfs(target: Path) -> list[Path]:
    """Collect target PDF or recursively collect non-output PDFs under target folder."""
    if target.is_file():
        if target.suffix.lower() == ".pdf" and not is_already_surgipdf_output(target):
            return [target]
        return []
    if target.is_dir():
        found = [
            p
            for p in target.rglob("*")
            if p.is_file()
            and p.suffix.lower() == ".pdf"
            and not is_already_surgipdf_output(p)
        ]
        found.sort(key=lambda p: str(p).lower())
        return found
    return []


@dataclass
class BatchItemResult:
    source: Path
    output: Path
    success: bool
    input_bytes: int = 0
    output_bytes: int = 0
    error: str = ""


@dataclass
class BatchSummary:
    target: Path
    profile: str
    items: list[BatchItemResult] = field(default_factory=list)

    @property
    def succeeded(self) -> int:
        return sum(1 for i in self.items if i.success)

    @property
    def failed(self) -> int:
        return sum(1 for i in self.items if not i.success)

    @property
    def total_input_bytes(self) -> int:
        return sum(i.input_bytes for i in self.items if i.success)

    @property
    def total_output_bytes(self) -> int:
        return sum(i.output_bytes for i in self.items if i.success)


def _compress_one_worker(
    args: tuple[Path, Path, str, bool],
) -> BatchItemResult:
    src, dst, profile_val, verify_qa = args
    config = CompressionConfig.from_profile(profile_val, verify_perceptual=verify_qa)
    pipeline = SurgiPDFPipeline(config=config)
    try:
        tel = pipeline.compress(src, dst)
        return BatchItemResult(
            source=src,
            output=dst,
            success=True,
            input_bytes=tel.input_bytes,
            output_bytes=tel.output_bytes,
        )
    except Exception as exc:
        return BatchItemResult(
            source=src,
            output=dst,
            success=False,
            input_bytes=src.stat().st_size if src.exists() else 0,
            error=str(exc),
        )


def run_batch(
    target: str | Path,
    profile: QualityProfile | str = QualityProfile.BALANCED,
    suffix_template: str = "-surgiPDF-{profile}",
    verify_qa: bool = False,
    overwrite: bool = False,
    on_progress: Callable[[int, int, BatchItemResult], None] | None = None,
) -> BatchSummary:
    """Compress a single PDF or all PDFs recursively under a folder (parallel for >=3 files)."""
    norm_target = normalize_explorer_path(target)
    prof = QualityProfile(profile)
    pdfs = collect_pdfs(norm_target)
    summary = BatchSummary(target=norm_target, profile=prof.value)
    total = len(pdfs)
    if total == 0:
        return summary

    tasks = [
        (
            src,
            src if overwrite else build_output_path(src, prof, suffix_template=suffix_template),
            prof.value,
            verify_qa,
        )
        for src in pdfs
    ]

    if total >= 3:
        import __main__

        main_file = getattr(__main__, "__file__", None)
        can_spawn = bool(main_file and os.path.isfile(str(main_file))) or bool(
            getattr(__import__("sys"), "frozen", False)
        )
        if can_spawn:
            workers = min(total, os.cpu_count() or 4)
            try:
                with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
                    for idx, item in enumerate(pool.map(_compress_one_worker, tasks), start=1):
                        summary.items.append(item)
                        if on_progress is not None:
                            on_progress(idx, total, item)
                return summary
            except Exception:
                summary.items.clear()

    for idx, task in enumerate(tasks, start=1):
        item = _compress_one_worker(task)
        summary.items.append(item)
        if on_progress is not None:
            on_progress(idx, total, item)

    return summary
