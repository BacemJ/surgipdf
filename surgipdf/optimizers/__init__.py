"""Document-wide structural, deduplication, and MRC optimizers."""

from surgipdf.optimizers.deduplicator import GlobalDeduplicator
from surgipdf.optimizers.mrc_segmenter import MRCSegmenter
from surgipdf.optimizers.structure import StructureOptimizer

__all__ = [
    "GlobalDeduplicator",
    "MRCSegmenter",
    "StructureOptimizer",
]

