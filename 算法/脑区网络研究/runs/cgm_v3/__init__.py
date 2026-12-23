"""CGM v3: Unified, Zero-Hack Co-Moving Gauge-Delta Dual-Channel Architecture."""

from .cgm_v3_model import (
    CGMv3Backbone,
    CGMv3Layer,
    CGMv3PlusSWAAdapter,
    CGMv3SeqModel,
    split_heads_v3,
)

__all__ = [
    "CGMv3Backbone",
    "CGMv3Layer",
    "CGMv3PlusSWAAdapter",
    "CGMv3SeqModel",
    "split_heads_v3",
]
