"""Quantization utilities.

Provides functions for applying quantization to models.
"""

from typing import Optional, Dict, Any, Type
import torch
import torch.nn as nn

from inferno.quantization.config import QuantizationConfig, QuantizationMethod
from inferno.utils.logger import get_logger

logger = get_logger(__name__)


class QuantizedLinear(nn.Module):
    """Base class for quantized linear layers."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        config: Optional[QuantizationConfig] = None,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.config = config or QuantizationConfig()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


class Int8Linear(QuantizedLinear):
    """INT8 quantized linear layer."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        config: Optional[QuantizationConfig] = None,
    ):
        super().__init__(in_features, out_features, bias, config)

        # Quantized weights (INT8)
        self.register_buffer(
            "weight",
            torch.zeros(out_features, in_features, dtype=torch.int8)
        )

        # Scale factors
        self.register_buffer(
            "weight_scale",
            torch.ones(out_features, dtype=torch.float32)
        )

        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter("bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Dequantize weights
        weight_fp = self.weight.float() * self.weight_scale.unsqueeze(1)

        # Linear operation
        output = torch.nn.functional.linear(x, weight_fp, self.bias)

        return output

    @classmethod
    def from_float(cls, linear: nn.Linear, config: Optional[QuantizationConfig] = None):
        """Convert float linear to INT8."""
        quant_linear = cls(
            linear.in_features,
            linear.out_features,
            bias=linear.bias is not None,
            config=config,
        )

        # Quantize weights
        weight = linear.weight.data
        scale = weight.abs().max(dim=1).values / 127.0
        scale = torch.clamp(scale, min=1e-10)

        quant_weight = torch.round(weight / scale.unsqueeze(1)).to(torch.int8)

        quant_linear.weight.copy_(quant_weight)
        quant_linear.weight_scale.copy_(scale)

        if linear.bias is not None:
            quant_linear.bias.data.copy_(linear.bias.data)

        return quant_linear


class FP8Linear(QuantizedLinear):
    """FP8 quantized linear layer."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        config: Optional[QuantizationConfig] = None,
    ):
        super().__init__(in_features, out_features, bias, config)

        # Store as float16 (FP8 requires special hardware support)
        self.weight = nn.Parameter(
            torch.zeros(out_features, in_features, dtype=torch.float16)
        )

        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features, dtype=torch.float16))
        else:
            self.register_parameter("bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # For now, just use float16
        # True FP8 requires specific hardware and software support
        return torch.nn.functional.linear(x.half(), self.weight, self.bias).to(x.dtype)


def get_quantized_linear(
    config: QuantizationConfig,
) -> Type[nn.Module]:
    """Get the appropriate quantized linear class.

    Args:
        config: Quantization configuration.

    Returns:
        Quantized linear class.
    """
    if config.method == QuantizationMethod.NONE:
        return nn.Linear

    if config.method == QuantizationMethod.INT8:
        return Int8Linear

    if config.method == QuantizationMethod.FP8:
        return FP8Linear

    # For AWQ, GPTQ, etc., would need specialized implementations
    # or integration with external libraries
    logger.warning(
        f"Quantization method {config.method} not fully implemented, "
        f"using standard linear"
    )
    return nn.Linear


def quantize_model(
    model: nn.Module,
    config: QuantizationConfig,
    modules_to_skip: Optional[list] = None,
) -> nn.Module:
    """Apply quantization to a model.

    Args:
        model: Model to quantize.
        config: Quantization configuration.
        modules_to_skip: Module names to skip.

    Returns:
        Quantized model.
    """
    if not config.is_quantized:
        return model

    modules_to_skip = modules_to_skip or []

    def quantize_module(module: nn.Module, name: str) -> nn.Module:
        if any(skip in name for skip in modules_to_skip):
            return module

        if isinstance(module, nn.Linear):
            if config.method == QuantizationMethod.INT8:
                return Int8Linear.from_float(module, config)
            elif config.method == QuantizationMethod.FP8:
                quant = FP8Linear(
                    module.in_features,
                    module.out_features,
                    bias=module.bias is not None,
                    config=config,
                )
                quant.weight.data.copy_(module.weight.data.half())
                if module.bias is not None:
                    quant.bias.data.copy_(module.bias.data.half())
                return quant

        return module

    # Replace modules
    for name, module in list(model.named_modules()):
        if "." in name:
            parent_name, child_name = name.rsplit(".", 1)
            parent = dict(model.named_modules())[parent_name]
        else:
            parent = model
            child_name = name

        new_module = quantize_module(module, name)
        if new_module is not module:
            setattr(parent, child_name, new_module)

    logger.info(f"Applied {config.method} quantization to model")
    return model


def estimate_quantized_memory(
    model_config: Any,
    quant_config: QuantizationConfig,
) -> int:
    """Estimate memory usage for quantized model.

    Args:
        model_config: Model configuration.
        quant_config: Quantization configuration.

    Returns:
        Estimated memory in bytes.
    """
    # Rough estimation based on parameter count
    hidden_size = getattr(model_config, "hidden_size", 4096)
    num_layers = getattr(model_config, "num_hidden_layers", 32)
    vocab_size = getattr(model_config, "vocab_size", 32000)
    intermediate_size = getattr(model_config, "intermediate_size", hidden_size * 4)

    # Approximate parameter count
    # Attention: 4 * hidden^2 per layer
    # MLP: 3 * hidden * intermediate per layer
    # Embedding: vocab * hidden

    attn_params = 4 * hidden_size * hidden_size * num_layers
    mlp_params = 3 * hidden_size * intermediate_size * num_layers
    embed_params = vocab_size * hidden_size * 2  # input + output embeddings

    total_params = attn_params + mlp_params + embed_params

    # Bytes per parameter based on quantization
    bits = quant_config.bits if quant_config.is_quantized else 16
    bytes_per_param = bits / 8

    return int(total_params * bytes_per_param)
