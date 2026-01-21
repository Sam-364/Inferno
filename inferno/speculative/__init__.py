"""Speculative decoding module for Inferno.

Implements speculative decoding for faster autoregressive generation
by using a smaller draft model to speculate tokens that are then
verified by the target model.
"""

from inferno.speculative.rejection_sampler import RejectionSampler
from inferno.speculative.spec_decode import SpeculativeDecoder

__all__ = [
    "RejectionSampler",
    "SpeculativeDecoder",
]
