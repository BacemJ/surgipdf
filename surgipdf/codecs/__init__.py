"""Target output codec backends for SurgiPDF."""

from surgipdf.codecs.base import CodecAdapter, CodecResult
from surgipdf.codecs.flate_indexed import FlateIndexedCodec, zopfli_compress
from surgipdf.codecs.future_codecs import BrotliCodec, JPEGXLCodec
from surgipdf.codecs.jbig2_codec import JBIG2Codec, binarize_grayscale
from surgipdf.codecs.jp2_codec import JP2Codec

__all__ = [
    "BrotliCodec",
    "CodecAdapter",
    "CodecResult",
    "FlateIndexedCodec",
    "JBIG2Codec",
    "JP2Codec",
    "JPEGXLCodec",
    "binarize_grayscale",
    "zopfli_compress",
]

