"""Format-specific PDF object handlers and dispatcher registry."""

from surgipdf.objects.base import ObjectContext, ObjectHandler, ObjectResult
from surgipdf.objects.ccitt import CCITTHandler
from surgipdf.objects.flate import FlateHandler
from surgipdf.objects.jbig2 import JBIG2Handler
from surgipdf.objects.jp2 import JP2Handler
from surgipdf.objects.jpeg import JPEGHandler
from surgipdf.objects.lzw import LZWHandler
from surgipdf.objects.registry import ObjectRegistry
from surgipdf.objects.rle import RLEHandler
from surgipdf.objects.smask import SMaskHandler

__all__ = [
    "CCITTHandler",
    "FlateHandler",
    "JBIG2Handler",
    "JP2Handler",
    "JPEGHandler",
    "LZWHandler",
    "ObjectContext",
    "ObjectHandler",
    "ObjectRegistry",
    "ObjectResult",
    "RLEHandler",
    "SMaskHandler",
]

