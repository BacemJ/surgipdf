"""Per-stage and per-object telemetry tracking for SurgiPDF."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class ObjectEvent:
    """Telemetry record for a single PDF object decision."""

    object_id: str
    category: str
    source_format: str
    target_codec: str
    decision: str  # "skipped", "transformed", "rolled_back", "deduplicated", "purged"
    bytes_before: int
    bytes_after: int
    reason: str = ""
    min_dpi: float | None = None
    downsampled: bool = False

    @property
    def bytes_saved(self) -> int:
        return self.bytes_before - self.bytes_after


@dataclass
class StageTelemetry:
    """Timing and aggregate savings for one pipeline stage."""

    stage: str
    duration_ms: float = 0.0
    objects_processed: int = 0
    objects_transformed: int = 0
    objects_skipped: int = 0
    objects_rolled_back: int = 0
    bytes_before: int = 0
    bytes_after: int = 0
    notes: dict[str, Any] = field(default_factory=dict)

    @property
    def bytes_saved(self) -> int:
        return self.bytes_before - self.bytes_after


@dataclass
class PerceptualAuditResult:
    """Visual fidelity scores collected during Stage 6 QA (optional)."""

    pages_checked: int = 0
    min_ms_ssim: float = 1.0
    mean_ms_ssim: float = 1.0
    min_psnr_db: float = float("inf")
    mean_psnr_db: float = float("inf")
    per_page: list[dict[str, float]] = field(default_factory=list)


@dataclass
class PipelineTelemetry:
    """Complete telemetry report emitted by SurgiPDFPipeline."""

    input_path: str
    output_path: str
    profile: str
    input_bytes: int = 0
    output_bytes: int = 0
    total_duration_ms: float = 0.0
    stages: list[StageTelemetry] = field(default_factory=list)
    events: list[ObjectEvent] = field(default_factory=list)
    perceptual_audit: PerceptualAuditResult | None = None

    @property
    def bytes_saved(self) -> int:
        return self.input_bytes - self.output_bytes

    @property
    def reduction_percent(self) -> float:
        if self.input_bytes <= 0:
            return 0.0
        return (self.bytes_saved / self.input_bytes) * 100.0

    def category_breakdown(self) -> dict[str, dict[str, int]]:
        """Aggregate bytes before, after, saved, and object counts per category."""
        summary: dict[str, dict[str, int]] = {}
        for ev in self.events:
            bucket = summary.setdefault(
                ev.category,
                {
                    "count": 0,
                    "transformed": 0,
                    "skipped": 0,
                    "rolled_back": 0,
                    "bytes_before": 0,
                    "bytes_after": 0,
                    "bytes_saved": 0,
                },
            )
            bucket["count"] += 1
            if ev.decision in ("transformed", "deduplicated", "purged"):
                bucket["transformed"] += 1
            elif ev.decision == "skipped":
                bucket["skipped"] += 1
            elif ev.decision == "rolled_back":
                bucket["rolled_back"] += 1
            bucket["bytes_before"] += ev.bytes_before
            bucket["bytes_after"] += ev.bytes_after
            bucket["bytes_saved"] += ev.bytes_saved
        return summary

    def to_dict(self) -> dict[str, Any]:
        """Serialize telemetry into a JSON-compatible dictionary."""
        data = {
            "input_path": self.input_path,
            "output_path": self.output_path,
            "profile": self.profile,
            "input_bytes": self.input_bytes,
            "output_bytes": self.output_bytes,
            "bytes_saved": self.bytes_saved,
            "reduction_percent": round(self.reduction_percent, 2),
            "total_duration_ms": round(self.total_duration_ms, 2),
            "category_breakdown": self.category_breakdown(),
            "stages": [
                {
                    **asdict(s),
                    "duration_ms": round(s.duration_ms, 2),
                    "bytes_saved": s.bytes_saved,
                }
                for s in self.stages
            ],
            "events": [asdict(e) for e in self.events],
        }
        if self.perceptual_audit is not None:
            pa = asdict(self.perceptual_audit)
            if pa["min_psnr_db"] == float("inf"):
                pa["min_psnr_db"] = None
            if pa["mean_psnr_db"] == float("inf"):
                pa["mean_psnr_db"] = None
            data["perceptual_audit"] = pa
        return data

    def to_json(self, indent: int = 2) -> str:
        """Render telemetry as formatted JSON."""
        return json.dumps(self.to_dict(), indent=indent)


class StageTimer:
    """Context manager measuring wall-clock duration in milliseconds."""

    def __init__(self) -> None:
        self._start = 0.0
        self.elapsed_ms = 0.0

    def __enter__(self) -> "StageTimer":
        self._start = time.perf_counter()
        return self

    def __exit__(self, *_: object) -> None:
        self.elapsed_ms = (time.perf_counter() - self._start) * 1000.0

