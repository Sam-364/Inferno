# Inferno - Production-Grade LLM Inference Engine

Inferno is a high-performance LLM inference engine that combines the best features from vLLM and SGLang:

- **PagedAttention** (vLLM): Efficient KV cache management using virtual memory concepts
- **RadixAttention** (SGLang): Advanced prefix caching using radix tree structure
- **Continuous Batching**: Dynamic batching for high throughput
- **Chunked Prefill**: Better latency characteristics for long prompts
- **Speculative Decoding**: Faster autoregressive generation
- **OpenAI-compatible API**: Drop-in replacement for existing infrastructure

## Features

- High-throughput inference with continuous batching
- Memory-efficient KV cache with PagedAttention
- Automatic prefix caching with RadixTree
- Support for multiple model architectures (Llama, Mistral, Qwen, Phi)
- OpenAI-compatible REST API
- Streaming generation support
- Tensor parallelism for multi-GPU inference
- INT8/FP8 quantization support

## Installation

```bash
pip install -e .
```

Or with optional dependencies:

```bash
pip install -e ".[dev]"  # Development dependencies
pip install -e ".[flash]"  # FlashAttention support
```

## Quick Start

### Python API

```python
from inferno import LLM, SamplingParams

# Create engine
llm = LLM.from_model("meta-llama/Llama-2-7b-hf")

# Generate
outputs = llm.generate(
    ["Hello, my name is"],
    SamplingParams(temperature=0.7, max_tokens=100),
)

for output in outputs:
    print(output.outputs[0].text)
```

### Async API

```python
import asyncio
from inferno import AsyncLLM, SamplingParams

async def main():
    engine = AsyncLLM.from_model("meta-llama/Llama-2-7b-hf")
    await engine.initialize()

    # Streaming generation
    async for output in engine.generate_stream(
        "Once upon a time",
        SamplingParams(max_tokens=100),
    ):
        print(output.outputs[0].text, end="", flush=True)

    await engine.shutdown()

asyncio.run(main())
```

### REST API Server

Start the OpenAI-compatible API server:

```bash
inferno --model meta-llama/Llama-2-7b-hf --port 8000
```

Or using Python:

```bash
python -m inferno.api.server --model meta-llama/Llama-2-7b-hf
```

Then use with any OpenAI client:

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="dummy")

response = client.chat.completions.create(
    model="meta-llama/Llama-2-7b-hf",
    messages=[{"role": "user", "content": "Hello!"}],
)
print(response.choices[0].message.content)
```

## Supported Models

- **Llama**: Llama, Llama-2, Llama-3
- **Mistral**: Mistral-7B, Mixtral-8x7B
- **Qwen**: Qwen, Qwen2, Qwen2.5
- **Phi**: Phi-2, Phi-3

## Configuration

### Sampling Parameters

```python
from inferno import SamplingParams

# Greedy decoding
params = SamplingParams.greedy(max_tokens=100)

# Random sampling
params = SamplingParams.sample(
    temperature=0.7,
    top_p=0.9,
    max_tokens=100,
)

# Advanced options
params = SamplingParams(
    temperature=0.7,
    top_p=0.9,
    top_k=50,
    min_p=0.05,
    repetition_penalty=1.1,
    presence_penalty=0.1,
    frequency_penalty=0.1,
    max_tokens=100,
    stop=["END"],
    seed=42,
)
```

### Engine Configuration

```python
from inferno import LLM

llm = LLM.from_model(
    "meta-llama/Llama-2-7b-hf",
    dtype="float16",  # or "bfloat16", "auto"
    gpu_memory_utilization=0.9,  # Fraction for KV cache
    max_model_len=4096,  # Maximum sequence length
    tensor_parallel_size=1,  # Number of GPUs
    enable_prefix_caching=True,  # RadixTree caching
)
```

## Architecture

```
inferno/
├── core/           # Engine and orchestration
├── memory/         # PagedAttention memory management
├── cache/          # RadixTree prefix caching
├── scheduler/      # Continuous batching scheduler
├── model/          # Model architectures
├── attention/      # Attention backends
├── sampling/       # Sampling strategies
├── speculative/    # Speculative decoding
├── distributed/    # Tensor/pipeline parallelism
├── quantization/   # INT8/FP8 quantization
└── api/            # OpenAI-compatible REST API
```

## Development

### Running Tests

```bash
pytest tests/ -v
```

### Running Demo

```bash
python examples/demo_inference.py --model meta-llama/Llama-2-7b-hf --demo all
```

## Key Algorithms

### PagedAttention

Maps logical blocks to physical blocks (like virtual memory):
- Block size of 16 tokens for good balance
- Copy-on-write for beam search efficiency
- Swap to CPU when GPU memory pressure

### RadixTree Prefix Caching

Compressed prefix tree storing KV cache block references:
- O(n) prefix matching where n = prompt length
- Automatic sharing across requests with common prefixes
- LRU eviction when cache full

### Continuous Batching

- Never waits for batch to complete
- Schedules decode tokens first (one per running sequence)
- Chunks large prefills to maintain decode latency
- Preemption when memory exhausted

## License

Apache License 2.0
