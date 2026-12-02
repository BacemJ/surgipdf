"""Command-line interface for SurgiPDF."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import click

from surgipdf.config import CompressionConfig, QualityProfile
from surgipdf.pipeline import SurgiPDFPipeline


def _fmt_bytes(n: int) -> str:
    if abs(n) < 1024:
        return f"{n} B"
    if abs(n) < 1024 * 1024:
        return f"{n / 1024.0:.1f} KB"
    return f"{n / (1024.0 * 1024.0):.2f} MB"


@click.command(context_settings={"help_option_names": ["-h", "--help"]})
@click.argument("input_pdf", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.argument("output_pdf", required=False, type=click.Path(dir_okay=False, path_type=Path))
@click.option(
    "--profile",
    type=click.Choice([p.value for p in QualityProfile], case_sensitive=False),
    default=QualityProfile.BALANCED.value,
    show_default=True,
    help="Compression quality/density profile.",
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
    input_pdf: Path,
    output_pdf: Path | None,
    profile: str,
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
    """Surgically compress INPUT_PDF to OUTPUT_PDF without perceptible visual loss."""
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
        click.echo("Error: OUTPUT_PDF is required unless --audit-only is set.", err=True)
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


if __name__ == "__main__":
    main()

