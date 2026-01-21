#!/usr/bin/env python3
"""Demo script for Inferno inference engine.

This script demonstrates the basic usage of Inferno for:
1. Simple text generation
2. Batch generation
3. Streaming generation
4. Chat completion

Usage:
    python examples/demo_inference.py --model meta-llama/Llama-2-7b-hf
    python examples/demo_inference.py --model mistralai/Mistral-7B-v0.1
"""

import argparse
import asyncio
import time
from typing import Optional

# Add parent directory to path for development
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from inferno import LLM, AsyncLLM, SamplingParams


def demo_simple_generation(model_name: str, prompt: str):
    """Demo: Simple text generation."""
    print("\n" + "=" * 60)
    print("Demo 1: Simple Text Generation")
    print("=" * 60)

    # Create engine
    print(f"\nLoading model: {model_name}")
    llm = LLM.from_model(model_name)

    # Generate
    sampling_params = SamplingParams(
        temperature=0.7,
        top_p=0.9,
        max_tokens=100,
    )

    print(f"\nPrompt: {prompt}")
    print("\nGenerating...")

    start = time.time()
    outputs = llm.generate([prompt], sampling_params)
    elapsed = time.time() - start

    # Print results
    for output in outputs:
        print(f"\nGenerated text:")
        print("-" * 40)
        print(output.outputs[0].text)
        print("-" * 40)
        print(f"\nTokens: {output.num_generated_tokens}")
        print(f"Time: {elapsed:.2f}s")
        print(f"Tokens/s: {output.num_generated_tokens / elapsed:.2f}")


def demo_batch_generation(model_name: str):
    """Demo: Batch generation."""
    print("\n" + "=" * 60)
    print("Demo 2: Batch Generation")
    print("=" * 60)

    prompts = [
        "The capital of France is",
        "Machine learning is",
        "The best programming language is",
        "Artificial intelligence will",
    ]

    print(f"\nLoading model: {model_name}")
    llm = LLM.from_model(model_name)

    sampling_params = SamplingParams(
        temperature=0.5,
        max_tokens=50,
    )

    print(f"\nProcessing {len(prompts)} prompts...")

    start = time.time()
    outputs = llm.generate(prompts, sampling_params, use_tqdm=True)
    elapsed = time.time() - start

    print("\nResults:")
    print("-" * 40)

    total_tokens = 0
    for i, output in enumerate(outputs):
        print(f"\n[{i+1}] Prompt: {prompts[i]}")
        print(f"    Output: {output.outputs[0].text}")
        total_tokens += output.num_generated_tokens

    print("-" * 40)
    print(f"\nTotal time: {elapsed:.2f}s")
    print(f"Total tokens: {total_tokens}")
    print(f"Throughput: {total_tokens / elapsed:.2f} tokens/s")


async def demo_async_generation(model_name: str):
    """Demo: Async generation with streaming."""
    print("\n" + "=" * 60)
    print("Demo 3: Async Streaming Generation")
    print("=" * 60)

    prompt = "Once upon a time in a galaxy far, far away"

    print(f"\nLoading model: {model_name}")
    engine = AsyncLLM.from_model(model_name)
    await engine.initialize()

    sampling_params = SamplingParams(
        temperature=0.8,
        max_tokens=200,
    )

    print(f"\nPrompt: {prompt}")
    print("\nStreaming output:")
    print("-" * 40)

    start = time.time()
    token_count = 0

    async for output in engine.generate_stream(
        prompt=prompt,
        sampling_params=sampling_params,
    ):
        for completion in output.outputs:
            # Print incrementally
            print(completion.text, end="", flush=True)
            token_count = len(completion.token_ids)

    elapsed = time.time() - start

    print("\n" + "-" * 40)
    print(f"\nTokens: {token_count}")
    print(f"Time: {elapsed:.2f}s")
    print(f"Tokens/s: {token_count / elapsed:.2f}")

    await engine.shutdown()


def demo_sampling_strategies(model_name: str):
    """Demo: Different sampling strategies."""
    print("\n" + "=" * 60)
    print("Demo 4: Sampling Strategies")
    print("=" * 60)

    prompt = "The meaning of life is"

    print(f"\nLoading model: {model_name}")
    llm = LLM.from_model(model_name)

    strategies = [
        ("Greedy", SamplingParams.greedy(max_tokens=50)),
        ("Temperature 0.5", SamplingParams.sample(temperature=0.5, max_tokens=50)),
        ("Temperature 1.0", SamplingParams.sample(temperature=1.0, max_tokens=50)),
        ("Top-p 0.9", SamplingParams.sample(temperature=0.7, top_p=0.9, max_tokens=50)),
        ("Top-k 50", SamplingParams(temperature=0.7, top_k=50, max_tokens=50)),
    ]

    print(f"\nPrompt: {prompt}")

    for name, params in strategies:
        outputs = llm.generate([prompt], params)
        print(f"\n{name}:")
        print(f"  {outputs[0].outputs[0].text}")


def demo_stop_sequences(model_name: str):
    """Demo: Stop sequences."""
    print("\n" + "=" * 60)
    print("Demo 5: Stop Sequences")
    print("=" * 60)

    prompt = "Count from 1 to 10: 1, 2, 3,"

    print(f"\nLoading model: {model_name}")
    llm = LLM.from_model(model_name)

    # Without stop sequence
    params_no_stop = SamplingParams(temperature=0.1, max_tokens=50)
    outputs = llm.generate([prompt], params_no_stop)
    print(f"\nWithout stop sequence:")
    print(f"  {outputs[0].outputs[0].text}")

    # With stop sequence
    params_with_stop = SamplingParams(
        temperature=0.1,
        max_tokens=50,
        stop=["7"],
    )
    outputs = llm.generate([prompt], params_with_stop)
    print(f"\nWith stop='7':")
    print(f"  {outputs[0].outputs[0].text}")


def main():
    parser = argparse.ArgumentParser(description="Inferno Demo")
    parser.add_argument(
        "--model",
        type=str,
        default="meta-llama/Llama-2-7b-hf",
        help="Model name or path",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default="Hello, my name is",
        help="Prompt for simple generation demo",
    )
    parser.add_argument(
        "--demo",
        type=str,
        choices=["simple", "batch", "stream", "sampling", "stop", "all"],
        default="simple",
        help="Which demo to run",
    )
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Trust remote code",
    )

    args = parser.parse_args()

    print("\n" + "=" * 60)
    print("INFERNO - LLM Inference Engine Demo")
    print("=" * 60)
    print(f"Model: {args.model}")

    if args.demo in ["simple", "all"]:
        demo_simple_generation(args.model, args.prompt)

    if args.demo in ["batch", "all"]:
        demo_batch_generation(args.model)

    if args.demo in ["stream", "all"]:
        asyncio.run(demo_async_generation(args.model))

    if args.demo in ["sampling", "all"]:
        demo_sampling_strategies(args.model)

    if args.demo in ["stop", "all"]:
        demo_stop_sequences(args.model)

    print("\n" + "=" * 60)
    print("Demo complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
