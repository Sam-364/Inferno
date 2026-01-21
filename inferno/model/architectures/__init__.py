"""Model architecture implementations."""

from inferno.model.architectures.registry import (
    ModelRegistry,
    register_model,
    get_model_class,
    get_supported_models,
)

__all__ = [
    "ModelRegistry",
    "register_model",
    "get_model_class",
    "get_supported_models",
]
