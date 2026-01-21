"""Inferno - Production-grade LLM inference engine.

Inferno combines the best features of vLLM and SGLang:
- PagedAttention for efficient KV cache management
- RadixAttention for advanced prefix caching
- Continuous batching for high throughput
- Chunked prefill for better latency
- OpenAI-compatible API

Example usage:
    ```python
    from inferno import LLM, SamplingParams

    # Create engine
    llm = LLM("meta-llama/Llama-2-7b-hf")

    # Generate
    outputs = llm.generate(
        ["Hello, my name is"],
        SamplingParams(temperature=0.7, max_tokens=100),
    )

    for output in outputs:
        print(output.outputs[0].text)
    ```
"""

from inferno.version import __version__, __version_info__
from inferno.sampling.params import SamplingParams, SamplingType
from inferno.core.config import (
    ModelConfig,
    CacheConfig,
    SchedulerConfig,
    EngineConfig,
)
from inferno.core.output import (
    RequestOutput,
    CompletionOutput,
)
from inferno.core.engine import InfernoEngine
from inferno.core.async_engine import AsyncInfernoEngine

# Convenient alias
LLM = InfernoEngine
AsyncLLM = AsyncInfernoEngine


def generate(
    model: str,
    prompts: list,
    sampling_params: SamplingParams = None,
    **kwargs,
) -> list:
    """Convenience function for one-shot generation.

    Args:
        model: Model name or path.
        prompts: List of prompts.
        sampling_params: Sampling parameters.
        **kwargs: Additional engine config.

    Returns:
        List of RequestOutput.
    """
    if sampling_params is None:
        sampling_params = SamplingParams()

    engine = LLM.from_model(model, **kwargs)
    return engine.generate(prompts, sampling_params)


__all__ = [
    # Version
    "__version__",
    "__version_info__",
    # Main classes
    "LLM",
    "AsyncLLM",
    "InfernoEngine",
    "AsyncInfernoEngine",
    # Sampling
    "SamplingParams",
    "SamplingType",
    # Config
    "ModelConfig",
    "CacheConfig",
    "SchedulerConfig",
    "EngineConfig",
    # Output
    "RequestOutput",
    "CompletionOutput",
    # Convenience
    "generate",
]
