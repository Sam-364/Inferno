#!/usr/bin/env python3
"""Resource estimation script for Inferno Inference Engine.

This script estimates the GPU memory, RAM, and storage requirements
for serving a model with the Inferno engine.

Usage:
    python scripts/estimate_resources.py <model_id>
    python scripts/estimate_resources.py meta-llama/Llama-2-7b-hf
    python scripts/estimate_resources.py --model mistralai/Mistral-7B-v0.1 --context-length 8192 --batch-size 32
"""

import argparse
import json
import sys
from dataclasses import dataclass
from typing import Optional, Dict, Any, Tuple
import math

try:
    import requests
    HAS_REQUESTS = True
except ImportError:
    HAS_REQUESTS = False

try:
    from huggingface_hub import hf_hub_download, HfApi
    HAS_HF_HUB = True
except ImportError:
    HAS_HF_HUB = False


@dataclass
class ModelConfig:
    """Model configuration for resource estimation."""
    name: str
    num_parameters: int
    num_layers: int
    hidden_size: int
    num_attention_heads: int
    num_kv_heads: int
    head_dim: int
    intermediate_size: int
    vocab_size: int
    max_position_embeddings: int

    # Optional architecture details
    architecture: str = "unknown"
    torch_dtype: str = "float16"

    @property
    def bytes_per_param(self) -> int:
        """Bytes per parameter based on dtype."""
        dtype_sizes = {
            "float32": 4,
            "float16": 2,
            "bfloat16": 2,
            "int8": 1,
            "int4": 0.5,
        }
        return dtype_sizes.get(self.torch_dtype, 2)


@dataclass
class ResourceEstimate:
    """Resource estimation results."""
    # Storage
    model_size_gb: float
    download_size_gb: float

    # GPU Memory
    model_memory_gb: float
    kv_cache_memory_gb: float
    activation_memory_gb: float
    cuda_overhead_gb: float
    total_gpu_memory_gb: float

    # RAM
    loading_ram_gb: float
    runtime_ram_gb: float

    # Recommendations
    min_gpu_memory_gb: float
    recommended_gpu_memory_gb: float
    can_run_on_gpu: Dict[str, bool]

    # Config used
    context_length: int
    batch_size: int
    dtype: str


def fetch_model_config(model_id: str) -> Optional[ModelConfig]:
    """Fetch model configuration from HuggingFace."""

    config = None

    # Try using huggingface_hub
    if HAS_HF_HUB:
        try:
            config_path = hf_hub_download(
                repo_id=model_id,
                filename="config.json",
            )
            with open(config_path, 'r') as f:
                config = json.load(f)
        except Exception as e:
            print(f"Warning: Could not fetch via huggingface_hub: {e}")

    # Fallback to direct API
    if config is None and HAS_REQUESTS:
        try:
            url = f"https://huggingface.co/{model_id}/raw/main/config.json"
            response = requests.get(url, timeout=10)
            if response.status_code == 200:
                config = response.json()
        except Exception as e:
            print(f"Warning: Could not fetch via API: {e}")

    if config is None:
        return None

    # Parse config
    return parse_hf_config(model_id, config)


def parse_hf_config(model_id: str, config: Dict[str, Any]) -> ModelConfig:
    """Parse HuggingFace config into ModelConfig."""

    # Get architecture type
    architectures = config.get("architectures", ["unknown"])
    architecture = architectures[0] if architectures else "unknown"

    # Extract dimensions
    hidden_size = config.get("hidden_size", config.get("n_embd", 4096))
    num_layers = config.get("num_hidden_layers", config.get("n_layer", 32))
    num_heads = config.get("num_attention_heads", config.get("n_head", 32))

    # KV heads (for GQA/MQA)
    num_kv_heads = config.get("num_key_value_heads",
                              config.get("num_kv_heads", num_heads))

    # Head dimension
    head_dim = config.get("head_dim", hidden_size // num_heads)

    # Other dimensions
    intermediate_size = config.get("intermediate_size",
                                   config.get("n_inner", hidden_size * 4))
    vocab_size = config.get("vocab_size", 32000)
    max_position = config.get("max_position_embeddings",
                              config.get("n_positions", 4096))

    # Dtype
    torch_dtype = config.get("torch_dtype", "float16")
    if torch_dtype == "float32":
        torch_dtype = "float16"  # Assume fp16 inference

    # Estimate parameters if not provided
    num_params = config.get("num_parameters", 0)
    if num_params == 0:
        num_params = estimate_parameters(
            num_layers, hidden_size, intermediate_size,
            vocab_size, num_heads, num_kv_heads, head_dim
        )

    return ModelConfig(
        name=model_id,
        num_parameters=num_params,
        num_layers=num_layers,
        hidden_size=hidden_size,
        num_attention_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        intermediate_size=intermediate_size,
        vocab_size=vocab_size,
        max_position_embeddings=max_position,
        architecture=architecture,
        torch_dtype=torch_dtype,
    )


def estimate_parameters(
    num_layers: int,
    hidden_size: int,
    intermediate_size: int,
    vocab_size: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
) -> int:
    """Estimate total parameters for a transformer model."""

    # Embedding layers
    embed_params = vocab_size * hidden_size  # Token embeddings

    # Per-layer parameters
    # Attention: Q, K, V projections + output projection
    q_params = hidden_size * (num_heads * head_dim)
    k_params = hidden_size * (num_kv_heads * head_dim)
    v_params = hidden_size * (num_kv_heads * head_dim)
    o_params = (num_heads * head_dim) * hidden_size
    attn_params = q_params + k_params + v_params + o_params

    # MLP: gate, up, down projections (for LLaMA-style)
    mlp_params = hidden_size * intermediate_size * 3  # gate + up + down

    # Layer norms (2 per layer)
    ln_params = hidden_size * 4  # 2 layer norms with weight + bias

    per_layer_params = attn_params + mlp_params + ln_params

    # Total
    total_params = embed_params + (num_layers * per_layer_params) + hidden_size

    return int(total_params)


def estimate_resources(
    config: ModelConfig,
    context_length: int = 4096,
    batch_size: int = 1,
    dtype: str = "float16",
    gpu_memory_utilization: float = 0.9,
) -> ResourceEstimate:
    """Estimate resource requirements for serving a model."""

    # Bytes per element
    dtype_bytes = {"float32": 4, "float16": 2, "bfloat16": 2, "int8": 1, "int4": 0.5}
    bytes_per_param = dtype_bytes.get(dtype, 2)

    # ===== Storage =====
    model_size_bytes = config.num_parameters * bytes_per_param
    model_size_gb = model_size_bytes / (1024**3)

    # Download size (safetensors are ~same size, pytorch may be larger)
    download_size_gb = model_size_gb * 1.1  # 10% overhead for metadata

    # ===== GPU Memory =====

    # 1. Model weights
    model_memory_gb = model_size_gb

    # 2. KV Cache memory
    # KV cache shape: [num_layers, 2, batch_size, num_kv_heads, context_length, head_dim]
    kv_cache_elements = (
        config.num_layers * 2 *  # 2 for K and V
        batch_size *
        config.num_kv_heads *
        context_length *
        config.head_dim
    )
    kv_cache_bytes = kv_cache_elements * bytes_per_param
    kv_cache_memory_gb = kv_cache_bytes / (1024**3)

    # 3. Activation memory (rough estimate for forward pass)
    # Activations during forward: ~4-6x hidden_size per token
    activation_elements = (
        batch_size * context_length * config.hidden_size * 6
    )
    activation_bytes = activation_elements * bytes_per_param
    activation_memory_gb = activation_bytes / (1024**3)

    # 4. CUDA overhead (kernels, workspace, fragmentation)
    cuda_overhead_gb = 0.5 + (model_memory_gb * 0.05)  # Base + 5% of model

    # Total GPU memory
    total_gpu_memory_gb = (
        model_memory_gb +
        kv_cache_memory_gb +
        activation_memory_gb +
        cuda_overhead_gb
    )

    # ===== RAM =====
    # Loading requires model in RAM before GPU transfer
    loading_ram_gb = model_size_gb * 1.5  # Overhead for loading

    # Runtime RAM (tokenizer, scheduler, etc.)
    runtime_ram_gb = 2.0 + (batch_size * context_length * 0.00001)

    # ===== Recommendations =====
    min_gpu_memory_gb = total_gpu_memory_gb / gpu_memory_utilization
    recommended_gpu_memory_gb = min_gpu_memory_gb * 1.2  # 20% headroom

    # Check common GPUs
    common_gpus = {
        "RTX 3060 (12GB)": 12,
        "RTX 3070 (8GB)": 8,
        "RTX 3070 Ti (8GB)": 8,
        "RTX 3080 (10GB)": 10,
        "RTX 3090 (24GB)": 24,
        "RTX 4070 (12GB)": 12,
        "RTX 4080 (16GB)": 16,
        "RTX 4090 (24GB)": 24,
        "A10G (24GB)": 24,
        "A100 (40GB)": 40,
        "A100 (80GB)": 80,
        "H100 (80GB)": 80,
    }

    can_run_on_gpu = {
        name: memory >= min_gpu_memory_gb
        for name, memory in common_gpus.items()
    }

    return ResourceEstimate(
        model_size_gb=model_size_gb,
        download_size_gb=download_size_gb,
        model_memory_gb=model_memory_gb,
        kv_cache_memory_gb=kv_cache_memory_gb,
        activation_memory_gb=activation_memory_gb,
        cuda_overhead_gb=cuda_overhead_gb,
        total_gpu_memory_gb=total_gpu_memory_gb,
        loading_ram_gb=loading_ram_gb,
        runtime_ram_gb=runtime_ram_gb,
        min_gpu_memory_gb=min_gpu_memory_gb,
        recommended_gpu_memory_gb=recommended_gpu_memory_gb,
        can_run_on_gpu=can_run_on_gpu,
        context_length=context_length,
        batch_size=batch_size,
        dtype=dtype,
    )


def format_size(gb: float) -> str:
    """Format size in human-readable format."""
    if gb >= 1:
        return f"{gb:.2f} GB"
    else:
        return f"{gb*1024:.0f} MB"


def print_report(config: ModelConfig, estimate: ResourceEstimate):
    """Print resource estimation report."""

    print("\n" + "="*70)
    print("INFERNO ENGINE - RESOURCE ESTIMATION REPORT")
    print("="*70)

    # Model Info
    print(f"\n{'MODEL INFORMATION':^70}")
    print("-"*70)
    print(f"  Model ID:           {config.name}")
    print(f"  Architecture:       {config.architecture}")
    print(f"  Parameters:         {config.num_parameters/1e9:.2f}B ({config.num_parameters:,})")
    print(f"  Layers:             {config.num_layers}")
    print(f"  Hidden Size:        {config.hidden_size}")
    print(f"  Attention Heads:    {config.num_attention_heads} (KV: {config.num_kv_heads})")
    print(f"  Head Dimension:     {config.head_dim}")
    print(f"  Vocabulary:         {config.vocab_size:,}")
    print(f"  Max Context:        {config.max_position_embeddings:,}")

    # Configuration
    print(f"\n{'INFERENCE CONFIGURATION':^70}")
    print("-"*70)
    print(f"  Data Type:          {estimate.dtype}")
    print(f"  Context Length:     {estimate.context_length:,} tokens")
    print(f"  Batch Size:         {estimate.batch_size}")

    # Storage Requirements
    print(f"\n{'STORAGE REQUIREMENTS':^70}")
    print("-"*70)
    print(f"  Model Weights:      {format_size(estimate.model_size_gb)}")
    print(f"  Download Size:      ~{format_size(estimate.download_size_gb)}")

    # GPU Memory Breakdown
    print(f"\n{'GPU MEMORY BREAKDOWN':^70}")
    print("-"*70)
    print(f"  Model Weights:      {format_size(estimate.model_memory_gb)}")
    print(f"  KV Cache:           {format_size(estimate.kv_cache_memory_gb)}")
    print(f"  Activations:        {format_size(estimate.activation_memory_gb)}")
    print(f"  CUDA Overhead:      {format_size(estimate.cuda_overhead_gb)}")
    print(f"  " + "-"*40)
    print(f"  TOTAL:              {format_size(estimate.total_gpu_memory_gb)}")

    # RAM Requirements
    print(f"\n{'RAM REQUIREMENTS':^70}")
    print("-"*70)
    print(f"  Loading (peak):     {format_size(estimate.loading_ram_gb)}")
    print(f"  Runtime:            {format_size(estimate.runtime_ram_gb)}")

    # Recommendations
    print(f"\n{'RECOMMENDATIONS':^70}")
    print("-"*70)
    print(f"  Minimum GPU VRAM:   {format_size(estimate.min_gpu_memory_gb)}")
    print(f"  Recommended VRAM:   {format_size(estimate.recommended_gpu_memory_gb)}")
    print(f"  Minimum RAM:        {format_size(estimate.loading_ram_gb + 4)}")

    # GPU Compatibility
    print(f"\n{'GPU COMPATIBILITY':^70}")
    print("-"*70)

    compatible = [(name, can) for name, can in estimate.can_run_on_gpu.items() if can]
    incompatible = [(name, can) for name, can in estimate.can_run_on_gpu.items() if not can]

    if compatible:
        print("  Compatible GPUs:")
        for name, _ in compatible:
            print(f"    ✓ {name}")

    if incompatible:
        print("  Insufficient VRAM:")
        for name, _ in incompatible:
            print(f"    ✗ {name}")

    # Tips
    print(f"\n{'OPTIMIZATION TIPS':^70}")
    print("-"*70)

    if estimate.min_gpu_memory_gb > 24:
        print("  • Consider using INT8 quantization to reduce memory by ~50%")
        print("  • Consider using INT4 quantization to reduce memory by ~75%")
    if estimate.kv_cache_memory_gb > estimate.model_memory_gb * 0.5:
        print("  • KV cache is significant - consider reducing context length")
        print("  • Use sliding window attention if model supports it")
    if estimate.batch_size > 1:
        print("  • Reduce batch size to lower memory usage")

    print("\n" + "="*70)

    # Command examples
    print(f"\n{'USAGE EXAMPLES':^70}")
    print("-"*70)
    print(f"\n  # Start the Inferno server:")
    print(f"  inferno serve --model {config.name}")
    print(f"\n  # With specific settings:")
    print(f"  inferno serve --model {config.name} \\")
    print(f"      --dtype {estimate.dtype} \\")
    print(f"      --max-model-len {estimate.context_length} \\")
    print(f"      --gpu-memory-utilization 0.9")

    if estimate.min_gpu_memory_gb > 8:
        print(f"\n  # With INT8 quantization (reduce memory ~50%):")
        print(f"  inferno serve --model {config.name} --quantization int8")

    print("\n" + "="*70 + "\n")


def main():
    parser = argparse.ArgumentParser(
        description="Estimate resource requirements for serving a model with Inferno",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python estimate_resources.py TinyLlama/TinyLlama-1.1B-Chat-v1.0
  python estimate_resources.py meta-llama/Llama-2-7b-hf --context-length 4096
  python estimate_resources.py mistralai/Mistral-7B-v0.1 --batch-size 8 --dtype int8
        """
    )
    parser.add_argument(
        "model",
        nargs="?",
        help="HuggingFace model ID (e.g., meta-llama/Llama-2-7b-hf)"
    )
    parser.add_argument(
        "--model", "-m",
        dest="model_flag",
        help="HuggingFace model ID (alternative)"
    )
    parser.add_argument(
        "--context-length", "-c",
        type=int,
        default=4096,
        help="Context length for inference (default: 4096)"
    )
    parser.add_argument(
        "--batch-size", "-b",
        type=int,
        default=1,
        help="Batch size for inference (default: 1)"
    )
    parser.add_argument(
        "--dtype", "-d",
        choices=["float32", "float16", "bfloat16", "int8", "int4"],
        default="float16",
        help="Data type for inference (default: float16)"
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output as JSON"
    )

    args = parser.parse_args()

    # Get model ID
    model_id = args.model or args.model_flag
    if not model_id:
        parser.print_help()
        print("\nError: Please provide a model ID")
        sys.exit(1)

    # Check dependencies
    if not HAS_REQUESTS and not HAS_HF_HUB:
        print("Error: Please install 'requests' or 'huggingface_hub'")
        print("  pip install requests")
        print("  pip install huggingface_hub")
        sys.exit(1)

    # Fetch model config
    print(f"Fetching model configuration for: {model_id}")
    config = fetch_model_config(model_id)

    if config is None:
        print(f"Error: Could not fetch configuration for model: {model_id}")
        print("Please check that the model ID is correct and accessible.")
        sys.exit(1)

    # Estimate resources
    estimate = estimate_resources(
        config=config,
        context_length=args.context_length,
        batch_size=args.batch_size,
        dtype=args.dtype,
    )

    if args.json:
        # JSON output
        output = {
            "model": {
                "name": config.name,
                "architecture": config.architecture,
                "parameters": config.num_parameters,
                "layers": config.num_layers,
                "hidden_size": config.hidden_size,
                "attention_heads": config.num_attention_heads,
                "kv_heads": config.num_kv_heads,
            },
            "config": {
                "dtype": estimate.dtype,
                "context_length": estimate.context_length,
                "batch_size": estimate.batch_size,
            },
            "storage": {
                "model_size_gb": round(estimate.model_size_gb, 2),
                "download_size_gb": round(estimate.download_size_gb, 2),
            },
            "gpu_memory": {
                "model_gb": round(estimate.model_memory_gb, 2),
                "kv_cache_gb": round(estimate.kv_cache_memory_gb, 2),
                "activations_gb": round(estimate.activation_memory_gb, 2),
                "overhead_gb": round(estimate.cuda_overhead_gb, 2),
                "total_gb": round(estimate.total_gpu_memory_gb, 2),
                "minimum_gb": round(estimate.min_gpu_memory_gb, 2),
                "recommended_gb": round(estimate.recommended_gpu_memory_gb, 2),
            },
            "ram": {
                "loading_gb": round(estimate.loading_ram_gb, 2),
                "runtime_gb": round(estimate.runtime_ram_gb, 2),
            },
            "compatibility": estimate.can_run_on_gpu,
        }
        print(json.dumps(output, indent=2))
    else:
        # Human-readable report
        print_report(config, estimate)


if __name__ == "__main__":
    main()
