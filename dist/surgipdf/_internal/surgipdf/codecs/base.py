"""Abstract codec interface and unified encoded-stream result."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class CodecResult:
    """Output produced by a SurgiPDF codec adapter."""

    data: bytes
    pdf_filter: str
    bits_per_component: int
    color_space: Any  # e.g. "/DeviceGray", "/DeviceRGB", or ("/Indexed", base, hival, bytes)
    width: int
    height: int
    decode_parms: dict[str, Any] | None = None
    decode_array: list[float] | None = None
    lossless: bool = True
    codec_name: str = ""
    notes: str = ""
    extra_entries: dict[str, Any] = field(default_factory=dict)


class CodecAdapter(ABC):
    """Decoupled target codec interface for future-ready stream swapping."""

    name: str = "base"
    pdf_filter: str = ""
    is_future_standard: bool = False

    @classmethod
    @abstractmethod
    def is_available(cls) -> bool:
        """Return True if the runtime backend for this codec is usable."""

    @abstractmethod
    def encode(self, *args: Any, **kwargs: Any) -> CodecResult:
        """Encode input payload into a PDF-ready stream result."""

