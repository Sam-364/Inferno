"""Quantization module for Inferno.

Provides utilities for quantized model inference.
"""

from inferno.quantization.config import QuantizationConfig, QuantizationMethod
from inferno.quantization.quantize import (
    quantize_model,
    get_quantized_linear,
)

__all__ = [
    "QuantizationConfig",
    "QuantizationMethod",
    "quantize_model",
    "get_quantized_linear",
]
