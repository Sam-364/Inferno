"""Model weight loading utilities.

Handles loading model weights from HuggingFace format (safetensors/PyTorch)
and mapping them to Inferno model architectures.
"""

from typing import Optional, Dict, Any, Type, List, Iterator, Tuple
from pathlib import Path
import os
import json

import torch
import torch.nn as nn

from inferno.core.config import ModelConfig
from inferno.model.architectures.registry import (
    ModelRegistry,
    detect_model_type,
    get_model_class,
)
from inferno.utils.logger import get_logger

logger = get_logger(__name__)


class ModelLoader:
    """Loader for model weights.

    Handles loading from:
    - HuggingFace Hub models
    - Local directories with safetensors or PyTorch weights
    """

    def __init__(
        self,
        model_config: ModelConfig,
        device: str = "cuda",
        dtype: Optional[torch.dtype] = None,
    ):
        """Initialize model loader.

        Args:
            model_config: Model configuration.
            device: Target device.
            dtype: Target dtype (auto-detected if None).
        """
        self.model_config = model_config
        self.device = device
        self.dtype = dtype

    def load_model(self) -> nn.Module:
        """Load the model with weights.

        Returns:
            Loaded model ready for inference.
        """
        # Load HuggingFace config
        hf_config = self._load_hf_config()

        # Update model config from HF config
        self._update_model_config(hf_config)

        # Determine dtype
        dtype = self._resolve_dtype(hf_config)

        # Get model class
        model_class = self._get_model_class(hf_config)
        if model_class is None:
            raise ValueError(
                f"Unsupported model architecture: {hf_config.architectures}"
            )

        logger.info(f"Loading model: {self.model_config.model_name_or_path}")
        logger.info(f"Model class: {model_class.__name__}")
        logger.info(f"Dtype: {dtype}")

        # Create model instance
        model = model_class.from_config(hf_config)

        # Load weights
        self._load_weights(model, dtype)

        # Move to device
        model = model.to(device=self.device, dtype=dtype)
        model.eval()

        logger.info(f"Model loaded successfully on {self.device}")
        return model

    def _load_hf_config(self) -> Any:
        """Load HuggingFace model config."""
        from transformers import AutoConfig

        config = AutoConfig.from_pretrained(
            self.model_config.model_name_or_path,
            revision=self.model_config.revision,
            trust_remote_code=self.model_config.trust_remote_code,
        )
        return config

    def _update_model_config(self, hf_config: Any) -> None:
        """Update model config from HuggingFace config."""
        self.model_config.vocab_size = getattr(hf_config, "vocab_size", None)
        self.model_config.hidden_size = getattr(hf_config, "hidden_size", None)
        self.model_config.num_hidden_layers = getattr(hf_config, "num_hidden_layers", None)
        self.model_config.num_attention_heads = getattr(hf_config, "num_attention_heads", None)
        self.model_config.num_kv_heads = getattr(
            hf_config, "num_key_value_heads",
            getattr(hf_config, "num_attention_heads", None)
        )
        self.model_config.intermediate_size = getattr(hf_config, "intermediate_size", None)
        self.model_config.rope_theta = getattr(hf_config, "rope_theta", 10000.0)
        self.model_config.rope_scaling = getattr(hf_config, "rope_scaling", None)

        if self.model_config.max_model_len is None:
            self.model_config.max_model_len = getattr(
                hf_config, "max_position_embeddings", 4096
            )

        # Compute head_dim
        if (
            self.model_config.hidden_size
            and self.model_config.num_attention_heads
        ):
            self.model_config.head_dim = (
                self.model_config.hidden_size // self.model_config.num_attention_heads
            )

    def _resolve_dtype(self, hf_config: Any) -> torch.dtype:
        """Resolve the target dtype."""
        if self.dtype is not None:
            return self.dtype

        dtype_str = self.model_config.dtype

        if dtype_str == "auto":
            # Try to detect from config
            if hasattr(hf_config, "torch_dtype"):
                config_dtype = hf_config.torch_dtype
                if isinstance(config_dtype, torch.dtype):
                    return config_dtype
                elif isinstance(config_dtype, str):
                    dtype_str = config_dtype

            # Default based on device capability
            if self.device == "cuda" and torch.cuda.is_available():
                # Check for bfloat16 support
                if torch.cuda.is_bf16_supported():
                    return torch.bfloat16
                return torch.float16
            return torch.float32

        dtype_map = {
            "float16": torch.float16,
            "float32": torch.float32,
            "bfloat16": torch.bfloat16,
            "half": torch.float16,
            "float": torch.float32,
        }

        return dtype_map.get(dtype_str, torch.float16)

    def _get_model_class(self, hf_config: Any) -> Optional[Type]:
        """Get model class for the architecture."""
        # Import all architectures to ensure registration
        from inferno.model.architectures import llama, mistral, qwen, phi

        # Detect model type
        model_type = detect_model_type(hf_config)
        if model_type:
            return ModelRegistry.get_model_class(model_type)

        # Try architectures directly
        if hasattr(hf_config, "architectures"):
            for arch in hf_config.architectures:
                model_class = get_model_class(arch)
                if model_class:
                    return model_class

        return None

    def _load_weights(self, model: nn.Module, dtype: torch.dtype) -> None:
        """Load weights into model."""
        model_path = self.model_config.model_name_or_path

        # Get weight files
        weight_files = self._get_weight_files(model_path)

        if not weight_files:
            logger.warning("No weight files found, model has random weights")
            return

        logger.info(f"Loading weights from {len(weight_files)} file(s)")

        # Load state dict
        state_dict = {}
        for weight_file in weight_files:
            file_state = self._load_weight_file(weight_file, dtype)
            state_dict.update(file_state)

        # Map and load weights
        mapped_state = self._map_weights(state_dict, model)
        missing, unexpected = model.load_state_dict(mapped_state, strict=False)

        if missing:
            logger.warning(f"Missing keys: {missing[:5]}..." if len(missing) > 5 else f"Missing keys: {missing}")
        if unexpected:
            logger.warning(f"Unexpected keys: {unexpected[:5]}..." if len(unexpected) > 5 else f"Unexpected keys: {unexpected}")

    def _get_weight_files(self, model_path: str) -> List[Path]:
        """Get list of weight files."""
        from huggingface_hub import hf_hub_download, list_repo_files

        # Check if local path
        local_path = Path(model_path)
        if local_path.exists():
            # Look for safetensors first
            safetensor_files = list(local_path.glob("*.safetensors"))
            if safetensor_files:
                return sorted(safetensor_files)

            # Look for PyTorch files
            pt_files = list(local_path.glob("*.bin"))
            if pt_files:
                return sorted(pt_files)

            return []

        # HuggingFace Hub
        try:
            files = list_repo_files(model_path, revision=self.model_config.revision)

            # Prefer safetensors
            safetensor_files = [f for f in files if f.endswith(".safetensors")]
            if safetensor_files:
                return [
                    Path(hf_hub_download(model_path, f, revision=self.model_config.revision))
                    for f in safetensor_files
                    if "model" in f or f.startswith("model")
                ]

            # Fall back to PyTorch
            pt_files = [f for f in files if f.endswith(".bin")]
            return [
                Path(hf_hub_download(model_path, f, revision=self.model_config.revision))
                for f in pt_files
                if "pytorch_model" in f
            ]
        except Exception as e:
            logger.error(f"Error accessing HuggingFace Hub: {e}")
            return []

    def _load_weight_file(
        self,
        weight_file: Path,
        dtype: torch.dtype,
    ) -> Dict[str, torch.Tensor]:
        """Load weights from a single file."""
        if weight_file.suffix == ".safetensors":
            from safetensors.torch import load_file
            return load_file(str(weight_file))
        else:
            return torch.load(str(weight_file), map_location="cpu")

    def _map_weights(
        self,
        state_dict: Dict[str, torch.Tensor],
        model: nn.Module,
    ) -> Dict[str, torch.Tensor]:
        """Map HuggingFace weights to Inferno model.

        Handles common naming differences between HF and Inferno models.
        """
        mapped = {}

        # Common prefix mappings
        prefix_map = {
            "model.": "",
            "transformer.": "",
            "gpt_neox.": "",
        }

        # Common layer name mappings
        layer_map = {
            "self_attn.q_proj": "self_attn.q_proj",
            "self_attn.k_proj": "self_attn.k_proj",
            "self_attn.v_proj": "self_attn.v_proj",
            "self_attn.o_proj": "self_attn.o_proj",
            "self_attn.dense": "self_attn.dense",
            "mlp.gate_proj": "mlp.gate_proj",
            "mlp.up_proj": "mlp.up_proj",
            "mlp.down_proj": "mlp.down_proj",
            "mlp.fc1": "mlp.fc1",
            "mlp.fc2": "mlp.fc2",
            "input_layernorm": "input_layernorm",
            "post_attention_layernorm": "post_attention_layernorm",
            "final_layernorm": "final_layernorm",
        }

        model_state_keys = set(model.state_dict().keys())

        for key, tensor in state_dict.items():
            new_key = key

            # Apply prefix mapping
            for prefix, replacement in prefix_map.items():
                if new_key.startswith(prefix):
                    new_key = replacement + new_key[len(prefix):]
                    break

            # Check if key exists in model
            if new_key in model_state_keys:
                mapped[new_key] = tensor
            elif key in model_state_keys:
                mapped[key] = tensor
            else:
                # Try to find a match
                for model_key in model_state_keys:
                    if key.endswith(model_key.split(".")[-1]):
                        # Partial match on final component
                        if model_key not in mapped:
                            mapped[model_key] = tensor
                            break

        return mapped


def load_model(
    model_name_or_path: str,
    dtype: str = "auto",
    device: str = "cuda",
    trust_remote_code: bool = False,
    revision: Optional[str] = None,
    **kwargs,
) -> nn.Module:
    """Convenience function to load a model.

    Args:
        model_name_or_path: HuggingFace model name or path.
        dtype: Data type ("auto", "float16", "bfloat16", "float32").
        device: Target device.
        trust_remote_code: Whether to trust remote code.
        revision: Model revision.
        **kwargs: Additional config options.

    Returns:
        Loaded model.
    """
    model_config = ModelConfig(
        model_name_or_path=model_name_or_path,
        dtype=dtype,
        trust_remote_code=trust_remote_code,
        revision=revision,
    )

    loader = ModelLoader(model_config, device=device)
    return loader.load_model()
