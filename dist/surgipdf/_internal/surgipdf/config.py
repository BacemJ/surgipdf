"""Configuration profiles and parameters for SurgiPDF."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Literal


class QualityProfile(str, Enum):
    """Predefined quality/size trade-off profiles."""

    IMPERCEPTIBLE = "imperceptible"
    BALANCED = "balanced"
    MAX = "max"
    FUTURE_JXL = "future-jxl"


@dataclass
class CompressionConfig:
    """Configuration controlling every stage of the SurgiPDF pipeline."""

    profile: QualityProfile = QualityProfile.BALANCED

    # DPI normalization
    max_dpi: float = 350.0

    # Perceptual quality targets (Invariant 1)
    target_psnr_db: float = 42.0
    target_ms_ssim: float = 0.995

    # Fast-skip heuristics (Invariant 3)
    jpeg_skip_bpp: float = 2.2
    flate_minimal_bytes: int = 128

    # Classifier thresholds (Invariant 4)
    mono_channel_tol: int = 4
    mono_black_thresh: int = 25
    mono_white_thresh: int = 230
    mono_extreme_ratio: float = 0.995
    flat_gradient_ratio: float = 0.90

    # Stage 1: Structure purge
    enable_structure_purge: bool = True
    purge_piece_info: bool = True
    purge_thumbnails: bool = True
    purge_xmp_metadata: bool = True

    # Stage 2: Global SHA-256 deduplication & ICC
    enable_deduplication: bool = True
    enable_icc_optimization: bool = True
    icc_bloat_threshold_bytes: int = 768

    # Stage 3: Font subsetting & merging
    enable_font_subsetting: bool = True

    # Stage 4: Vector & content stream optimization
    enable_vector_optimization: bool = True
    coord_precision: int = 3
    matrix_precision: int = 5
    cull_offpage_paths: bool = True

    # Stage 5: Raster & SMask optimization
    enable_raster_optimization: bool = True
    enable_smask_optimization: bool = True
    zopfli_iterations: int = 15
    jbig2_mode: Literal["auto", "jbig2enc", "mq", "mmr"] = "auto"
    jbig2_mq_pixel_limit: int = 600_000
    jbig2enc_path: str | None = None

    # Optional MRC segmentation (Phase 5)
    enable_mrc: bool = False
    mrc_min_dpi: float = 150.0
    mrc_background_dpi: float = 150.0
    # Closed-loop gate: PSNR/MS-SSIM of the composited page, judged at this render DPI
    mrc_gate_dpi: float = 300.0
    # Soft-mask coverage depth for anti-aliased ink (1 = hard JBIG2 stencil only)
    mrc_alpha_bits: int = 4
    # Fringe share (anti-aliased / all ink pixels) below which a hard JBIG2 stencil is used
    mrc_stencil_fringe_ratio: float = 0.08

    # Future-ready codec adapters (Invariant 6)
    use_future_jxl: bool = False
    use_future_brotli: bool = False

    # Stage 6: Packaging & Perceptual Audit
    pack_object_streams: bool = True
    verify_perceptual: bool = False
    qa_render_dpi: int = 150

    # Optional extra exclusions
    extra_metadata_keys_to_purge: tuple[str, ...] = field(
        default_factory=lambda: ("/PieceInfo", "/Thumb")
    )

    @classmethod
    def from_profile(
        cls,
        profile: QualityProfile | str,
        **overrides: object,
    ) -> "CompressionConfig":
        """Create a CompressionConfig preset from a QualityProfile name or enum."""
        prof = QualityProfile(profile)
        if prof == QualityProfile.IMPERCEPTIBLE:
            base = cls(
                profile=prof,
                max_dpi=350.0,
                target_psnr_db=45.0,
                target_ms_ssim=0.997,
                coord_precision=3,
                cull_offpage_paths=True,
                purge_xmp_metadata=False,
                zopfli_iterations=15,
            )
        elif prof == QualityProfile.BALANCED:
            base = cls(
                profile=prof,
                max_dpi=350.0,
                target_psnr_db=42.0,
                target_ms_ssim=0.995,
                coord_precision=3,
                cull_offpage_paths=True,
                purge_xmp_metadata=True,
                zopfli_iterations=15,
                # MRC is gated by the same PSNR/MS-SSIM invariants (closed-loop), so it is safe by default
                enable_mrc=True,
            )
        elif prof == QualityProfile.MAX:
            base = cls(
                profile=prof,
                max_dpi=300.0,
                target_psnr_db=41.5,
                target_ms_ssim=0.995,
                coord_precision=2,
                cull_offpage_paths=True,
                purge_xmp_metadata=True,
                zopfli_iterations=25,
                enable_mrc=True,
            )
        elif prof == QualityProfile.FUTURE_JXL:
            base = cls(
                profile=prof,
                max_dpi=350.0,
                target_psnr_db=42.5,
                target_ms_ssim=0.995,
                coord_precision=3,
                cull_offpage_paths=True,
                purge_xmp_metadata=True,
                use_future_jxl=True,
                use_future_brotli=True,
            )
        else:
            base = cls()

        for key, value in overrides.items():
            if not hasattr(base, key):
                raise ValueError(f"Unknown CompressionConfig option: {key}")
            setattr(base, key, value)
        return base

