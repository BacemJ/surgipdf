"""Command-line interface for SurgiPDF."""

from __future__ import annotations

import json
import multiprocessing
import sys
from pathlib import Path

import click

from surgipdf.batch import BatchItemResult, run_batch
from surgipdf.config import CompressionConfig, QualityProfile
from surgipdf.pipeline import SurgiPDFPipeline
from surgipdf.windows_menu import install_context_menu, uninstall_context_menu


def _fmt_bytes(n: int) -> str:
    if abs(n) < 1024:
        return f"{n} B"
    if abs(n) < 1024 * 1024:
        return f"{n / 1024.0:.1f} KB"
    return f"{n / (1024.0 * 1024.0):.2f} MB"


@click.command(context_settings={"help_option_names": ["-h", "--help"]})
@click.argument("input_pdf", required=False, type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.argument("output_pdf", required=False, type=click.Path(dir_okay=False, path_type=Path))
@click.option(
    "--profile",
    type=click.Choice([p.value for p in QualityProfile], case_sensitive=False),
    default=QualityProfile.BALANCED.value,
    show_default=True,
    help="Compression quality/density profile.",
)
@click.option(
    "--batch",
    "batch_target",
    type=str,
    default=None,
    help="Compress a PDF file or recursively compress a folder/subfolders using -surgiPDF-<profile> suffix.",
)
@click.option(
    "--suffix",
    default="-surgiPDF-{profile}",
    show_default=True,
    help="Output stem suffix template used in --batch mode.",
)
@click.option(
    "--overwrite",
    is_flag=True,
    default=False,
    help="Overwrite original PDF file(s) in place instead of writing a suffixed copy.",
)
@click.option(
    "--pause/--no-pause",
    default=False,
    show_default=True,
    help="Wait for Enter before exiting after --batch completes (useful from Windows Explorer).",
)
@click.option(
    "--install-context-menu",
    "install_flag",
    is_flag=True,
    default=False,
    help="Register `SurgiPDF` (max profile: overwrite or -surgiPDF copy) in Windows 11 Explorer right-click menu (HKCU).",
)
@click.option(
    "--uninstall-context-menu",
    "uninstall_flag",
    is_flag=True,
    default=False,
    help="Remove SurgiPDF entries from Windows 11 Explorer right-click menu (HKCU).",
)
@click.option(
    "--max-dpi",
    type=float,
    default=None,
    help="Override maximum rendered DPI ceiling (default 350, or 300 in max profile).",
)
@click.option(
    "--mrc/--no-mrc",
    default=None,
    help="Enable or disable Mixed Raster Content (MRC) text+photo splitting.",
)
@click.option(
    "--jbig2-mode",
    type=click.Choice(["auto", "jbig2enc", "mq", "mmr"], case_sensitive=False),
    default="auto",
    show_default=True,
    help="JBIG2 backend strategy.",
)
@click.option(
    "--verify-qa/--no-verify-qa",
    default=False,
    show_default=True,
    help="Run Stage 6 visual perceptual audit (MS-SSIM & PSNR) via MuPDF.",
)
@click.option(
    "--qa-dpi",
    type=int,
    default=150,
    show_default=True,
    help="Rendering DPI for --verify-qa perceptual comparison.",
)
@click.option(
    "--report-json",
    type=click.Path(dir_okay=False, path_type=Path),
    default=None,
    help="Write detailed JSON telemetry or audit report to path.",
)
@click.option(
    "--audit-only",
    is_flag=True,
    default=False,
    help="Inspect PDF bloat without writing an output PDF.",
)
@click.option("--no-fonts", is_flag=True, default=False, help="Skip Stage 3 font subsetting.")
@click.option("--no-vectors", is_flag=True, default=False, help="Skip Stage 4 vector cleanup.")
@click.option("--no-dedup", is_flag=True, default=False, help="Skip Stage 2 SHA-256 deduplication.")
def main(
    input_pdf: Path | None,
    output_pdf: Path | None,
    profile: str,
    batch_target: str | None,
    suffix: str,
    overwrite: bool,
    pause: bool,
    install_flag: bool,
    uninstall_flag: bool,
    max_dpi: float | None,
    mrc: bool | None,
    jbig2_mode: str,
    verify_qa: bool,
    qa_dpi: int,
    report_json: Path | None,
    audit_only: bool,
    no_fonts: bool,
    no_vectors: bool,
    no_dedup: bool,
) -> None:
    """Surgically compress INPUT_PDF to OUTPUT_PDF, or run batch/Windows Explorer mode."""
    if install_flag:
        keys = install_context_menu()
        click.echo("Registered SurgiPDF Windows context menu entries:")
        for k in keys:
            click.echo(f"  - {k}")
        return

    if uninstall_flag:
        removed = uninstall_context_menu()
        if removed:
            click.echo("Removed SurgiPDF Windows context menu entries:")
            for k in removed:
                click.echo(f"  - {k}")
        else:
            click.echo("No SurgiPDF Windows context menu entries found.")
        return

    if batch_target is not None:
        _handle_batch(batch_target, profile, suffix, overwrite, verify_qa, pause)
        return

    if input_pdf is None:
        if getattr(sys, "frozen", False) and sys.platform == "win32":
            keys = install_context_menu()
            click.echo("SurgiPDF portable setup complete!")
            click.echo("Registered Windows 11 Explorer right-click menu entries:")
            for k in keys:
                click.echo(f"  - {k}")
            click.echo("\nHow to use:")
            click.echo(
                '  Right-click any PDF or folder -> Show more options -> SurgiPDF -> '
                '"Overwrite original PDF" or "Save as -surgiPDF"'
            )
            click.echo("  (Always runs using the max compression profile.)")
            click.echo("  (To remove later, run: surgipdf.exe --uninstall-context-menu)")
            try:
                input("\nPress Enter to close...")
            except EOFError:
                pass
            return
        click.echo("Error: INPUT_PDF (or --batch / --install-context-menu) is required.", err=True)
        sys.exit(2)

    overrides: dict[str, object] = {
        "jbig2_mode": jbig2_mode.lower(),
        "verify_perceptual": verify_qa,
        "qa_render_dpi": qa_dpi,
    }
    if max_dpi is not None:
        overrides["max_dpi"] = max_dpi
    if mrc is not None:
        overrides["enable_mrc"] = mrc
    if no_fonts:
        overrides["enable_font_subsetting"] = False
    if no_vectors:
        overrides["enable_vector_optimization"] = False
    if no_dedup:
        overrides["enable_deduplication"] = False

    config = CompressionConfig.from_profile(profile, **overrides)
    pipeline = SurgiPDFPipeline(config=config)

    if audit_only:
        report = pipeline.audit(input_pdf)
        if report_json is not None:
            report_json.parent.mkdir(parents=True, exist_ok=True)
            report_json.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
        click.echo(json.dumps(report.to_dict(), indent=2))
        return

    if output_pdf is None:
        if overwrite:
            output_pdf = input_pdf
        else:
            click.echo(
                "Error: OUTPUT_PDF is required unless --audit-only or --overwrite is set.",
                err=True,
            )
            sys.exit(2)

    telemetry = pipeline.compress(input_pdf, output_pdf)

    if report_json is not None:
        report_json.parent.mkdir(parents=True, exist_ok=True)
        report_json.write_text(telemetry.to_json(indent=2), encoding="utf-8")

    click.echo(
        f"SurgiPDF [{config.profile.value}]: "
        f"{_fmt_bytes(telemetry.input_bytes)} -> {_fmt_bytes(telemetry.output_bytes)} "
        f"({telemetry.reduction_percent:.1f}% saved in {telemetry.total_duration_ms:.0f} ms)"
    )
    breakdown = telemetry.category_breakdown()
    if breakdown:
        for cat, stats in sorted(breakdown.items()):
            click.echo(
                f"  - {cat}: {stats['transformed']}/{stats['count']} optimized, "
                f"{stats['skipped']} skipped, {stats['rolled_back']} rolled back, "
                f"saved {_fmt_bytes(stats['bytes_saved'])}"
            )
    if telemetry.perceptual_audit is not None:
        pa = telemetry.perceptual_audit
        click.echo(
            f"  - Perceptual QA ({pa.pages_checked} pages @ {qa_dpi} DPI): "
            f"min MS-SSIM={pa.min_ms_ssim:.5f}, min PSNR={pa.min_psnr_db:.2f} dB"
        )


def _handle_batch(
    batch_target: str,
    profile: str,
    suffix: str,
    overwrite: bool,
    verify_qa: bool,
    pause: bool,
) -> None:
    mode_label = "overwrite original PDF" if overwrite else f"suffix {suffix}"
    click.echo(f"SurgiPDF [{profile}, {mode_label}] scanning: {batch_target}")

    def _on_progress(idx: int, total: int, item: BatchItemResult) -> None:
        if item.success:
            saved = (
                (1.0 - item.output_bytes / item.input_bytes) * 100.0
                if item.input_bytes > 0
                else 0.0
            )
            dst_label = (
                f"{item.output.name} (overwritten)"
                if item.output == item.source
                else item.output.name
            )
            click.echo(
                f"[{idx}/{total}] {item.source.name} -> {dst_label} "
                f"({_fmt_bytes(item.input_bytes)} -> {_fmt_bytes(item.output_bytes)}, {saved:.1f}% saved)"
            )
        else:
            click.echo(f"[{idx}/{total}] FAILED {item.source}: {item.error}", err=True)

    summary = run_batch(
        batch_target,
        profile=profile,
        suffix_template=suffix,
        verify_qa=verify_qa,
        overwrite=overwrite,
        on_progress=_on_progress,
    )

    if not summary.items:
        click.echo("No eligible PDF files found.")
    else:
        pct = (
            (1.0 - summary.total_output_bytes / summary.total_input_bytes) * 100.0
            if summary.total_input_bytes > 0
            else 0.0
        )
        click.echo(
            f"\nDone: {summary.succeeded} succeeded, {summary.failed} failed | "
            f"Total: {_fmt_bytes(summary.total_input_bytes)} -> "
            f"{_fmt_bytes(summary.total_output_bytes)} ({pct:.1f}% saved)"
        )

    if pause:
        try:
            input("\nPress Enter to close...")
        except EOFError:
            pass
    if summary.failed > 0:
        sys.exit(1)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
