"""Model registry for managing model architectures.

Provides a registry pattern for model architectures, allowing
automatic detection and instantiation of models based on config.
"""

from typing import Dict, Type, Optional, List, Callable, Any
from dataclasses import dataclass

from inferno.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class ModelInfo:
    """Information about a registered model."""

    name: str
    model_class: Type
    architectures: List[str]
    description: str = ""


class ModelRegistry:
    """Registry for model architectures.

    Allows registration and lookup of model classes by architecture name.
    """

    _registry: Dict[str, ModelInfo] = {}
    _arch_to_model: Dict[str, str] = {}

    @classmethod
    def register(
        cls,
        name: str,
        model_class: Type,
        architectures: List[str],
        description: str = "",
    ) -> None:
        """Register a model architecture.

        Args:
            name: Model name (e.g., "llama").
            model_class: Model class to instantiate.
            architectures: HuggingFace architecture names this handles.
            description: Model description.
        """
        info = ModelInfo(
            name=name,
            model_class=model_class,
            architectures=architectures,
            description=description,
        )
        cls._registry[name] = info

        # Map architectures to model name
        for arch in architectures:
            cls._arch_to_model[arch] = name
            cls._arch_to_model[arch.lower()] = name

        logger.debug(f"Registered model: {name} -> {architectures}")

    @classmethod
    def get_model_class(cls, name: str) -> Optional[Type]:
        """Get model class by name or architecture.

        Args:
            name: Model name or HuggingFace architecture.

        Returns:
            Model class or None if not found.
        """
        # Try direct name lookup
        if name in cls._registry:
            return cls._registry[name].model_class

        # Try architecture lookup
        if name in cls._arch_to_model:
            model_name = cls._arch_to_model[name]
            return cls._registry[model_name].model_class

        # Try lowercase
        name_lower = name.lower()
        if name_lower in cls._arch_to_model:
            model_name = cls._arch_to_model[name_lower]
            return cls._registry[model_name].model_class

        return None

    @classmethod
    def get_model_info(cls, name: str) -> Optional[ModelInfo]:
        """Get model info by name."""
        return cls._registry.get(name)

    @classmethod
    def list_models(cls) -> List[str]:
        """List all registered model names."""
        return list(cls._registry.keys())

    @classmethod
    def list_architectures(cls) -> List[str]:
        """List all supported HuggingFace architectures."""
        return list(cls._arch_to_model.keys())

    @classmethod
    def supports(cls, architecture: str) -> bool:
        """Check if an architecture is supported."""
        return (
            architecture in cls._arch_to_model
            or architecture.lower() in cls._arch_to_model
        )


def register_model(
    name: str,
    architectures: List[str],
    description: str = "",
) -> Callable:
    """Decorator for registering model classes.

    Usage:
        @register_model("llama", ["LlamaForCausalLM"])
        class LlamaModel:
            ...

    Args:
        name: Model name.
        architectures: HuggingFace architecture names.
        description: Model description.

    Returns:
        Decorator function.
    """
    def decorator(cls: Type) -> Type:
        ModelRegistry.register(
            name=name,
            model_class=cls,
            architectures=architectures,
            description=description,
        )
        return cls

    return decorator


def get_model_class(architecture: str) -> Optional[Type]:
    """Get model class for an architecture.

    Args:
        architecture: HuggingFace architecture name.

    Returns:
        Model class or None.
    """
    return ModelRegistry.get_model_class(architecture)


def get_supported_models() -> List[str]:
    """Get list of supported model names."""
    return ModelRegistry.list_models()


def detect_model_type(config: Any) -> Optional[str]:
    """Detect model type from HuggingFace config.

    Args:
        config: HuggingFace model config.

    Returns:
        Model type name or None.
    """
    # Try architectures list
    if hasattr(config, "architectures") and config.architectures:
        for arch in config.architectures:
            if ModelRegistry.supports(arch):
                return ModelRegistry._arch_to_model.get(
                    arch, ModelRegistry._arch_to_model.get(arch.lower())
                )

    # Try model_type
    if hasattr(config, "model_type"):
        model_type = config.model_type.lower()

        # Common mappings
        type_map = {
            "llama": "llama",
            "mistral": "mistral",
            "mixtral": "mistral",
            "qwen": "qwen",
            "qwen2": "qwen",
            "phi": "phi",
            "phi3": "phi",
        }

        if model_type in type_map:
            return type_map[model_type]

    return None
