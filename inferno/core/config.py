"""Configuration dataclasses for Inferno engine."""

from dataclasses import dataclass, field
from typing import Optional, Literal
from enum import Enum


class DeviceType(str, Enum):
    """Device types supported by Inferno."""

    CUDA = "cuda"
    CPU = "cpu"
    AUTO = "auto"


class AttentionBackend(str, Enum):
    """Attention backend implementations."""

    PAGED_ATTENTION = "paged_attention"
    FLASH_ATTENTION = "flash_attention"
    TORCH_SDPA = "torch_sdpa"
    AUTO = "auto"


class QuantizationMethod(str, Enum):
    """Quantization methods."""

    NONE = "none"
    AWQ = "awq"
    GPTQ = "gptq"
    BITSANDBYTES = "bitsandbytes"
    FP8 = "fp8"


@dataclass
class ModelConfig:
    """Configuration for the model.

    Attributes:
        model_name_or_path: HuggingFace model name or local path.
        tokenizer_name_or_path: Tokenizer name/path, defaults to model path.
        revision: Model revision/commit hash.
        dtype: Data type for model weights (float16, bfloat16, float32, auto).
        trust_remote_code: Whether to trust remote code from HuggingFace.
        max_model_len: Maximum sequence length the model can handle.
        vocab_size: Vocabulary size (usually auto-detected).
        hidden_size: Hidden dimension size.
        num_hidden_layers: Number of transformer layers.
        num_attention_heads: Number of attention heads.
        num_kv_heads: Number of key-value heads (for GQA/MQA).
        head_dim: Dimension per attention head.
        intermediate_size: FFN intermediate dimension.
        rope_theta: RoPE base frequency.
        rope_scaling: RoPE scaling configuration.
        quantization: Quantization method to use.
        load_format: Format for loading weights (auto, safetensors, pt).
    """

    model_name_or_path: str
    tokenizer_name_or_path: Optional[str] = None
    revision: Optional[str] = None
    dtype: Literal["float16", "bfloat16", "float32", "auto"] = "auto"
    trust_remote_code: bool = False
    max_model_len: Optional[int] = None

    # Model architecture (auto-detected from config)
    vocab_size: Optional[int] = None
    hidden_size: Optional[int] = None
    num_hidden_layers: Optional[int] = None
    num_attention_heads: Optional[int] = None
    num_kv_heads: Optional[int] = None
    head_dim: Optional[int] = None
    intermediate_size: Optional[int] = None
    rope_theta: float = 10000.0
    rope_scaling: Optional[dict] = None

    # Quantization
    quantization: QuantizationMethod = QuantizationMethod.NONE

    # Loading
    load_format: Literal["auto", "safetensors", "pt"] = "auto"

    def __post_init__(self):
        if self.tokenizer_name_or_path is None:
            self.tokenizer_name_or_path = self.model_name_or_path

        if self.head_dim is None and self.hidden_size and self.num_attention_heads:
            self.head_dim = self.hidden_size // self.num_attention_heads

    @property
    def is_quantized(self) -> bool:
        """Check if model uses quantization."""
        return self.quantization != QuantizationMethod.NONE


@dataclass
class CacheConfig:
    """Configuration for KV cache management.

    Attributes:
        block_size: Number of tokens per block (default 16).
        gpu_memory_utilization: Fraction of GPU memory to use for KV cache.
        swap_space_gb: CPU swap space in GB for offloading.
        num_gpu_blocks: Number of GPU blocks (computed if not set).
        num_cpu_blocks: Number of CPU blocks (computed if not set).
        enable_prefix_caching: Enable RadixTree prefix caching.
        sliding_window: Sliding window size for attention (None for full).
    """

    block_size: int = 16
    gpu_memory_utilization: float = 0.9
    swap_space_gb: float = 4.0
    num_gpu_blocks: Optional[int] = None
    num_cpu_blocks: Optional[int] = None
    enable_prefix_caching: bool = True
    sliding_window: Optional[int] = None

    def __post_init__(self):
        if not 0 < self.gpu_memory_utilization <= 1.0:
            raise ValueError("gpu_memory_utilization must be in (0, 1]")
        if self.block_size <= 0:
            raise ValueError("block_size must be positive")
        if self.swap_space_gb < 0:
            raise ValueError("swap_space_gb must be non-negative")


@dataclass
class SchedulerConfig:
    """Configuration for the scheduler.

    Attributes:
        max_num_seqs: Maximum number of sequences in a batch.
        max_num_batched_tokens: Maximum tokens per iteration.
        max_paddings: Maximum padding tokens allowed.
        chunked_prefill_size: Chunk size for prefill (None to disable).
        delay_factor: Delay factor for scheduling decisions.
        preemption_mode: How to handle preemption (recompute or swap).
        enable_chunked_prefill: Whether to enable chunked prefill.
    """

    max_num_seqs: int = 256
    max_num_batched_tokens: int = 8192
    max_paddings: int = 256
    chunked_prefill_size: Optional[int] = 512
    delay_factor: float = 0.0
    preemption_mode: Literal["recompute", "swap"] = "recompute"
    enable_chunked_prefill: bool = True

    def __post_init__(self):
        if self.max_num_seqs <= 0:
            raise ValueError("max_num_seqs must be positive")
        if self.max_num_batched_tokens <= 0:
            raise ValueError("max_num_batched_tokens must be positive")


@dataclass
class ParallelConfig:
    """Configuration for distributed inference.

    Attributes:
        tensor_parallel_size: Number of GPUs for tensor parallelism.
        pipeline_parallel_size: Number of stages for pipeline parallelism.
        worker_use_ray: Whether to use Ray for distributed workers.
        max_parallel_loading_workers: Max workers for parallel weight loading.
    """

    tensor_parallel_size: int = 1
    pipeline_parallel_size: int = 1
    worker_use_ray: bool = False
    max_parallel_loading_workers: Optional[int] = None

    @property
    def world_size(self) -> int:
        """Total number of parallel processes."""
        return self.tensor_parallel_size * self.pipeline_parallel_size


@dataclass
class SpeculativeConfig:
    """Configuration for speculative decoding.

    Attributes:
        enabled: Whether speculative decoding is enabled.
        draft_model: Path/name of the draft model.
        num_speculative_tokens: Number of tokens to speculate.
        draft_tensor_parallel_size: TP size for draft model.
    """

    enabled: bool = False
    draft_model: Optional[str] = None
    num_speculative_tokens: int = 5
    draft_tensor_parallel_size: int = 1


@dataclass
class EngineConfig:
    """Main configuration combining all sub-configs.

    Attributes:
        model_config: Model configuration.
        cache_config: KV cache configuration.
        scheduler_config: Scheduler configuration.
        parallel_config: Parallelism configuration.
        speculative_config: Speculative decoding configuration.
        device: Device to run on.
        attention_backend: Attention implementation to use.
        seed: Random seed for reproducibility.
        enforce_eager: Disable CUDA graphs.
    """

    model_config: ModelConfig
    cache_config: CacheConfig = field(default_factory=CacheConfig)
    scheduler_config: SchedulerConfig = field(default_factory=SchedulerConfig)
    parallel_config: ParallelConfig = field(default_factory=ParallelConfig)
    speculative_config: SpeculativeConfig = field(default_factory=SpeculativeConfig)
    device: DeviceType = DeviceType.AUTO
    attention_backend: AttentionBackend = AttentionBackend.AUTO
    seed: int = 0
    enforce_eager: bool = False

    def __post_init__(self):
        # Auto-select device
        if self.device == DeviceType.AUTO:
            import torch

            self.device = DeviceType.CUDA if torch.cuda.is_available() else DeviceType.CPU

        # Auto-select attention backend
        if self.attention_backend == AttentionBackend.AUTO:
            self.attention_backend = AttentionBackend.PAGED_ATTENTION

    @classmethod
    def from_model_name(
        cls,
        model_name_or_path: str,
        dtype: str = "auto",
        trust_remote_code: bool = False,
        **kwargs,
    ) -> "EngineConfig":
        """Create EngineConfig from model name with sensible defaults.

        Args:
            model_name_or_path: HuggingFace model name or path.
            dtype: Data type for weights.
            trust_remote_code: Whether to trust remote code.
            **kwargs: Additional config options.

        Returns:
            EngineConfig instance.
        """
        model_config = ModelConfig(
            model_name_or_path=model_name_or_path,
            dtype=dtype,
            trust_remote_code=trust_remote_code,
        )

        cache_config = CacheConfig(
            block_size=kwargs.pop("block_size", 16),
            gpu_memory_utilization=kwargs.pop("gpu_memory_utilization", 0.9),
            enable_prefix_caching=kwargs.pop("enable_prefix_caching", True),
        )

        scheduler_config = SchedulerConfig(
            max_num_seqs=kwargs.pop("max_num_seqs", 256),
            max_num_batched_tokens=kwargs.pop("max_num_batched_tokens", 8192),
        )

        parallel_config = ParallelConfig(
            tensor_parallel_size=kwargs.pop("tensor_parallel_size", 1),
        )

        return cls(
            model_config=model_config,
            cache_config=cache_config,
            scheduler_config=scheduler_config,
            parallel_config=parallel_config,
            seed=kwargs.pop("seed", 0),
            **kwargs,
        )
