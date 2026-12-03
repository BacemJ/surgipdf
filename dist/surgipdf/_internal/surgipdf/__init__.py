"""SurgiPDF: Surgical PDF Compression Library."""

from surgipdf.config import CompressionConfig, QualityProfile
from surgipdf.pipeline import SurgiPDFPipeline, compress_pdf
from surgipdf.telemetry import PipelineTelemetry

__all__ = [
    "CompressionConfig",
    "PipelineTelemetry",
    "QualityProfile",
    "SurgiPDFPipeline",
    "compress_pdf",
]

__version__ = "0.1.0"

