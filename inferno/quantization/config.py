"""Quantization configuration."""

from dataclasses import dataclass
from enum import Enum
from typing import Optional, List


class QuantizationMethod(str, Enum):
    """Quantization methods."""

    NONE = "none"
    AWQ = "awq"
    GPTQ = "gptq"
    BITSANDBYTES = "bitsandbytes"
    FP8 = "fp8"
    INT8 = "int8"


@dataclass
class QuantizationConfig:
    """Configuration for quantization.

    Attributes:
        method: Quantization method to use.
        bits: Number of bits for quantization.
        group_size: Group size for grouped quantization.
        desc_act: Whether to use descending activation order (GPTQ).
        sym: Whether to use symmetric quantization.
        modules_to_quantize: Specific modules to quantize (None = all).
    """

    method: QuantizationMethod = QuantizationMethod.NONE
    bits: int = 4
    group_size: int = 128
    desc_act: bool = False
    sym: bool = True
    modules_to_quantize: Optional[List[str]] = None

    @property
    def is_quantized(self) -> bool:
        return self.method != QuantizationMethod.NONE

    @classmethod
    def awq(
        cls,
        bits: int = 4,
        group_size: int = 128,
    ) -> "QuantizationConfig":
        """Create AWQ quantization config."""
        return cls(
            method=QuantizationMethod.AWQ,
            bits=bits,
            group_size=group_size,
        )

    @classmethod
    def gptq(
        cls,
        bits: int = 4,
        group_size: int = 128,
        desc_act: bool = False,
    ) -> "QuantizationConfig":
        """Create GPTQ quantization config."""
        return cls(
            method=QuantizationMethod.GPTQ,
            bits=bits,
            group_size=group_size,
            desc_act=desc_act,
        )

    @classmethod
    def bitsandbytes(
        cls,
        bits: int = 8,
    ) -> "QuantizationConfig":
        """Create bitsandbytes quantization config."""
        return cls(
            method=QuantizationMethod.BITSANDBYTES,
            bits=bits,
        )

    @classmethod
    def fp8(cls) -> "QuantizationConfig":
        """Create FP8 quantization config."""
        return cls(
            method=QuantizationMethod.FP8,
            bits=8,
        )
