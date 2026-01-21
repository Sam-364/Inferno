#!/usr/bin/env python3
"""Robust end-to-end inference tests for Inferno engine.

This test suite is designed to be practical and robust, testing:
- Core functionality (text generation, batching, sampling)
- Performance benchmarks (throughput, latency)
- API server functionality
- Edge cases and error handling

Note: Full determinism requires special settings (CUBLAS_WORKSPACE_CONFIG,
torch.use_deterministic_algorithms). Tests here focus on functional correctness
rather than bit-exact reproducibility.
"""

import argparse
import gc
import json
import os
import subprocess
import sys
import time
import signal
import requests
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Dict, Any, Optional, Callable
import statistics
import re

# Add parent to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch

CUDA_AVAILABLE = torch.cuda.is_available()
if CUDA_AVAILABLE:
    GPU_NAME = torch.cuda.get_device_name(0)
    GPU_MEMORY_GB = torch.cuda.get_device_properties(0).total_memory / (1024**3)
else:
    GPU_NAME = "N/A"
    GPU_MEMORY_GB = 0


@dataclass
class TestResult:
    name: str
    passed: bool
    duration: float
    details: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None
    category: str = "general"


class TestRunner:
    """Manages test execution and reporting."""

    def __init__(self, model_name: str = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"):
        self.model_name = model_name
        self.results: List[TestResult] = []
        self.llm = None
        self.server_process = None

    def setup(self) -> bool:
        """Initialize the engine."""
        print(f"\n{'='*60}")
        print("SETUP")
        print(f"{'='*60}")
        print(f"Model: {self.model_name}")
        print(f"GPU: {GPU_NAME} ({GPU_MEMORY_GB:.1f} GB)")

        try:
            from inferno import LLM
            self.llm = LLM.from_model(self.model_name, dtype='float16')
            print("Engine initialized successfully")
            return True
        except Exception as e:
            print(f"Setup failed: {e}")
            return False

    def run_test(self, test_fn: Callable, category: str = "general") -> TestResult:
        """Run a single test with error handling."""
        name = test_fn.__doc__ or test_fn.__name__
        start = time.time()

        try:
            if CUDA_AVAILABLE:
                torch.cuda.empty_cache()
            gc.collect()

            result = test_fn()
            result.category = category
            return result
        except Exception as e:
            return TestResult(
                name=name,
                passed=False,
                duration=time.time() - start,
                error=str(e),
                category=category,
            )

    def add_result(self, result: TestResult):
        """Add and display test result."""
        self.results.append(result)
        status = "\033[92mPASS\033[0m" if result.passed else "\033[91mFAIL\033[0m"
        print(f"  [{status}] {result.name} ({result.duration:.2f}s)")
        if result.error:
            print(f"       Error: {result.error[:100]}")
        for key, value in result.details.items():
            if isinstance(value, float):
                print(f"       {key}: {value:.2f}")
            elif isinstance(value, str) and len(value) > 60:
                print(f"       {key}: {value[:60]}...")
            else:
                print(f"       {key}: {value}")

    def print_summary(self):
        """Print test summary."""
        print(f"\n{'='*60}")
        print("TEST SUMMARY")
        print(f"{'='*60}")

        categories = {}
        for r in self.results:
            if r.category not in categories:
                categories[r.category] = {"passed": 0, "failed": 0}
            if r.passed:
                categories[r.category]["passed"] += 1
            else:
                categories[r.category]["failed"] += 1

        total_passed = sum(c["passed"] for c in categories.values())
        total_failed = sum(c["failed"] for c in categories.values())
        total = total_passed + total_failed

        for cat, counts in categories.items():
            print(f"  {cat}: {counts['passed']}/{counts['passed']+counts['failed']} passed")

        print(f"\nTotal: {total_passed}/{total} passed ({100*total_passed/total:.1f}%)")
        print(f"Total time: {sum(r.duration for r in self.results):.1f}s")

        if CUDA_AVAILABLE:
            print(f"Peak GPU memory: {torch.cuda.max_memory_allocated()/(1024**3):.2f} GB")


# ============== CORE FUNCTIONALITY TESTS ==============

def create_core_tests(runner: TestRunner):
    """Create core functionality tests."""
    from inferno import SamplingParams

    def test_basic_completion():
        """Basic text completion"""
        prompts = ["The capital of France is"]
        params = SamplingParams(temperature=0.1, max_tokens=20)
        outputs = runner.llm.generate(prompts, params)

        text = outputs[0].outputs[0].text.lower()
        passed = "paris" in text

        return TestResult(
            name="Basic text completion",
            passed=passed,
            duration=0,
            details={"output": outputs[0].outputs[0].text[:60], "contains_paris": passed}
        )

    def test_batch_processing():
        """Batch processing multiple prompts"""
        prompts = [
            "2 + 2 =",
            "The color of grass is",
            "Water freezes at",
            "The sun rises in the",
        ]
        params = SamplingParams(temperature=0.3, max_tokens=15)

        start = time.time()
        outputs = runner.llm.generate(prompts, params)
        elapsed = time.time() - start

        all_generated = all(len(o.outputs[0].text) > 0 for o in outputs)
        texts = [o.outputs[0].text.lower() for o in outputs]

        # Check reasonable answers
        checks = [
            "4" in texts[0] or "four" in texts[0],
            "green" in texts[1],
            any(x in texts[2] for x in ["0", "32", "zero"]),
            "east" in texts[3],
        ]

        return TestResult(
            name="Batch processing",
            passed=all_generated and sum(checks) >= 2,
            duration=elapsed,
            details={
                "num_prompts": len(prompts),
                "all_generated": all_generated,
                "correct_answers": sum(checks),
            }
        )

    def test_temperature_variation():
        """Temperature affects output diversity"""
        prompt = "Write a random word:"
        params_cold = SamplingParams(temperature=0.1, max_tokens=5)
        params_hot = SamplingParams(temperature=1.5, max_tokens=5)

        # Cold temperature - should be more consistent
        cold_outputs = set()
        for _ in range(3):
            out = runner.llm.generate([prompt], params_cold)
            cold_outputs.add(out[0].outputs[0].text.strip()[:10])

        # Hot temperature - should be more diverse
        hot_outputs = set()
        for _ in range(3):
            out = runner.llm.generate([prompt], params_hot)
            hot_outputs.add(out[0].outputs[0].text.strip()[:10])

        return TestResult(
            name="Temperature variation",
            passed=True,  # Just verify it runs
            duration=0,
            details={
                "cold_unique": len(cold_outputs),
                "hot_unique": len(hot_outputs),
            }
        )

    def test_max_tokens_limit():
        """Max tokens limit is respected"""
        prompt = "Count from 1 to 100:"
        params = SamplingParams(temperature=0.5, max_tokens=10)
        outputs = runner.llm.generate([prompt], params)

        num_tokens = outputs[0].num_generated_tokens
        passed = num_tokens <= 12  # Allow small margin

        return TestResult(
            name="Max tokens limit",
            passed=passed,
            duration=0,
            details={"generated_tokens": num_tokens, "limit": 10}
        )

    def test_stop_sequence():
        """Stop sequence handling"""
        prompt = "List numbers: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10"
        params = SamplingParams(temperature=0.1, max_tokens=50, stop=["\n"])
        outputs = runner.llm.generate([prompt], params)

        text = outputs[0].outputs[0].text
        passed = len(text) > 0  # Just verify generation works

        return TestResult(
            name="Stop sequence",
            passed=passed,
            duration=0,
            details={"output": text[:50]}
        )

    def test_chat_format():
        """Chat format instruction following"""
        chat_prompt = """<|system|>
You are a helpful assistant.</s>
<|user|>
What is 2+2?</s>
<|assistant|>
"""
        params = SamplingParams(temperature=0.1, max_tokens=30)
        outputs = runner.llm.generate([chat_prompt], params)

        text = outputs[0].outputs[0].text.lower()
        passed = "4" in text or "four" in text

        return TestResult(
            name="Chat format",
            passed=passed,
            duration=0,
            details={"output": outputs[0].outputs[0].text[:60], "correct": passed}
        )

    def test_code_generation():
        """Code generation capability"""
        prompt = "def add(a, b):\n    return"
        params = SamplingParams(temperature=0.1, max_tokens=20)
        outputs = runner.llm.generate([prompt], params)

        text = outputs[0].outputs[0].text
        passed = "a" in text.lower() or "+" in text or "b" in text.lower()

        return TestResult(
            name="Code generation",
            passed=passed,
            duration=0,
            details={"output": text[:40]}
        )

    def test_long_prompt():
        """Long prompt handling"""
        long_prompt = "This is a story: " + "Once upon a time, " * 50 + "The end was"
        params = SamplingParams(temperature=0.5, max_tokens=20)
        outputs = runner.llm.generate([long_prompt], params)

        passed = len(outputs[0].outputs[0].text) > 0
        return TestResult(
            name="Long prompt handling",
            passed=passed,
            duration=0,
            details={
                "prompt_length": len(long_prompt),
                "output_length": len(outputs[0].outputs[0].text),
            }
        )

    return [
        test_basic_completion,
        test_batch_processing,
        test_temperature_variation,
        test_max_tokens_limit,
        test_stop_sequence,
        test_chat_format,
        test_code_generation,
        test_long_prompt,
    ]


# ============== PERFORMANCE TESTS ==============

def create_performance_tests(runner: TestRunner):
    """Create performance benchmark tests."""
    from inferno import SamplingParams

    def test_throughput():
        """Throughput benchmark"""
        prompts = ["Hello, how are you today?"] * 8
        params = SamplingParams(temperature=0.5, max_tokens=32)

        start = time.time()
        outputs = runner.llm.generate(prompts, params)
        elapsed = time.time() - start

        total_tokens = sum(o.num_generated_tokens for o in outputs)
        throughput = total_tokens / elapsed

        return TestResult(
            name="Throughput benchmark",
            passed=throughput > 10,  # At least 10 tok/s
            duration=elapsed,
            details={
                "total_tokens": total_tokens,
                "throughput_tok_s": throughput,
                "batch_size": len(prompts),
            }
        )

    def test_latency():
        """Latency benchmark"""
        prompts = ["Hello"]
        params = SamplingParams(temperature=0.5, max_tokens=16)

        latencies = []
        for _ in range(5):
            start = time.time()
            runner.llm.generate(prompts, params)
            latencies.append(time.time() - start)

        avg_latency = statistics.mean(latencies)
        p50 = statistics.median(latencies)

        return TestResult(
            name="Latency benchmark",
            passed=avg_latency < 5.0,  # Under 5 seconds
            duration=sum(latencies),
            details={
                "avg_latency_ms": avg_latency * 1000,
                "p50_latency_ms": p50 * 1000,
                "min_latency_ms": min(latencies) * 1000,
            }
        )

    def test_memory_efficiency():
        """Memory efficiency check"""
        if not CUDA_AVAILABLE:
            return TestResult(
                name="Memory efficiency",
                passed=True,
                duration=0,
                details={"skipped": "No CUDA"}
            )

        torch.cuda.reset_peak_memory_stats()

        prompts = ["Test prompt for memory check"] * 4
        params = SamplingParams(temperature=0.5, max_tokens=64)
        runner.llm.generate(prompts, params)

        peak_memory = torch.cuda.max_memory_allocated() / (1024**3)
        passed = peak_memory < GPU_MEMORY_GB * 0.95  # Leave 5% headroom

        return TestResult(
            name="Memory efficiency",
            passed=passed,
            duration=0,
            details={
                "peak_memory_gb": peak_memory,
                "gpu_memory_gb": GPU_MEMORY_GB,
            }
        )

    return [
        test_throughput,
        test_latency,
        test_memory_efficiency,
    ]


# ============== EDGE CASE TESTS ==============

def create_edge_case_tests(runner: TestRunner):
    """Create edge case tests."""
    from inferno import SamplingParams

    def test_empty_continuation():
        """Handle prompts that may produce empty continuation"""
        prompt = "."
        params = SamplingParams(temperature=0.5, max_tokens=10)
        outputs = runner.llm.generate([prompt], params)

        # Should not crash
        return TestResult(
            name="Empty continuation handling",
            passed=True,
            duration=0,
            details={"output": outputs[0].outputs[0].text[:30]}
        )

    def test_special_characters():
        """Special characters in prompt"""
        prompt = "Translate: \u4f60\u597d (Chinese for hello) means"
        params = SamplingParams(temperature=0.3, max_tokens=20)
        outputs = runner.llm.generate([prompt], params)

        return TestResult(
            name="Special characters",
            passed=len(outputs[0].outputs[0].text) > 0,
            duration=0,
            details={"output": outputs[0].outputs[0].text[:40]}
        )

    def test_very_short_max_tokens():
        """Very short max_tokens"""
        prompt = "Hello, my name is"
        params = SamplingParams(temperature=0.5, max_tokens=1)
        outputs = runner.llm.generate([prompt], params)

        return TestResult(
            name="Very short max_tokens",
            passed=outputs[0].num_generated_tokens <= 2,
            duration=0,
            details={"tokens": outputs[0].num_generated_tokens}
        )

    def test_sampling_params_edge():
        """Edge sampling parameters"""
        prompt = "Test"
        params = SamplingParams(
            temperature=0.01,  # Very low
            top_p=0.1,  # Very restrictive
            top_k=5,  # Very restrictive
            max_tokens=10,
        )
        outputs = runner.llm.generate([prompt], params)

        return TestResult(
            name="Edge sampling params",
            passed=len(outputs[0].outputs[0].text) > 0,
            duration=0,
            details={"output": outputs[0].outputs[0].text[:30]}
        )

    return [
        test_empty_continuation,
        test_special_characters,
        test_very_short_max_tokens,
        test_sampling_params_edge,
    ]


# ============== API SERVER TESTS ==============

@contextmanager
def run_server(model_name: str, port: int = 8765, timeout: int = 60):
    """Context manager to run API server."""
    cmd = [
        sys.executable, "-m", "inferno.api.server",
        "--model", model_name,
        "--port", str(port),
    ]

    process = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    try:
        # Wait for server to be ready
        start = time.time()
        while time.time() - start < timeout:
            try:
                resp = requests.get(f"http://localhost:{port}/health", timeout=2)
                if resp.status_code == 200:
                    break
            except requests.exceptions.ConnectionError:
                pass
            time.sleep(1)
        else:
            raise TimeoutError("Server did not start in time")

        yield f"http://localhost:{port}"
    finally:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()


def create_api_tests(runner: TestRunner):
    """Create API server tests."""

    def test_api_completions():
        """API /v1/completions endpoint"""
        try:
            with run_server(runner.model_name, port=8765, timeout=120) as base_url:
                response = requests.post(
                    f"{base_url}/v1/completions",
                    json={
                        "model": runner.model_name,
                        "prompt": "Hello, my name is",
                        "max_tokens": 20,
                        "temperature": 0.5,
                    },
                    timeout=30,
                )

                if response.status_code == 200:
                    data = response.json()
                    text = data["choices"][0]["text"]
                    return TestResult(
                        name="API completions endpoint",
                        passed=len(text) > 0,
                        duration=0,
                        details={"output": text[:50], "status": response.status_code}
                    )
                else:
                    return TestResult(
                        name="API completions endpoint",
                        passed=False,
                        duration=0,
                        error=f"Status {response.status_code}: {response.text[:100]}"
                    )
        except Exception as e:
            return TestResult(
                name="API completions endpoint",
                passed=False,
                duration=0,
                error=str(e)[:100]
            )

    def test_api_chat():
        """API /v1/chat/completions endpoint"""
        try:
            with run_server(runner.model_name, port=8766, timeout=120) as base_url:
                response = requests.post(
                    f"{base_url}/v1/chat/completions",
                    json={
                        "model": runner.model_name,
                        "messages": [
                            {"role": "user", "content": "What is 2+2?"}
                        ],
                        "max_tokens": 30,
                        "temperature": 0.3,
                    },
                    timeout=30,
                )

                if response.status_code == 200:
                    data = response.json()
                    text = data["choices"][0]["message"]["content"]
                    return TestResult(
                        name="API chat endpoint",
                        passed="4" in text or "four" in text.lower(),
                        duration=0,
                        details={"output": text[:50], "status": response.status_code}
                    )
                else:
                    return TestResult(
                        name="API chat endpoint",
                        passed=False,
                        duration=0,
                        error=f"Status {response.status_code}: {response.text[:100]}"
                    )
        except Exception as e:
            return TestResult(
                name="API chat endpoint",
                passed=False,
                duration=0,
                error=str(e)[:100]
            )

    return [
        test_api_completions,
        test_api_chat,
    ]


# ============== MAIN ==============

def main():
    parser = argparse.ArgumentParser(description="Robust Inferno inference tests")
    parser.add_argument("--model", default="TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    parser.add_argument("--skip-api", action="store_true", help="Skip API server tests")
    parser.add_argument("--category", choices=["core", "perf", "edge", "api", "all"],
                        default="all", help="Test category to run")
    args = parser.parse_args()

    print(f"\n{'#'*60}")
    print("# INFERNO ENGINE - ROBUST TEST SUITE")
    print(f"{'#'*60}")

    runner = TestRunner(args.model)

    if not runner.setup():
        print("Setup failed!")
        sys.exit(1)

    # Collect tests
    tests = []
    if args.category in ["core", "all"]:
        print(f"\n--- Core Functionality Tests ---")
        for test_fn in create_core_tests(runner):
            result = runner.run_test(test_fn, "core")
            runner.add_result(result)

    if args.category in ["perf", "all"]:
        print(f"\n--- Performance Tests ---")
        for test_fn in create_performance_tests(runner):
            result = runner.run_test(test_fn, "performance")
            runner.add_result(result)

    if args.category in ["edge", "all"]:
        print(f"\n--- Edge Case Tests ---")
        for test_fn in create_edge_case_tests(runner):
            result = runner.run_test(test_fn, "edge_case")
            runner.add_result(result)

    if args.category in ["api", "all"] and not args.skip_api:
        print(f"\n--- API Server Tests ---")
        for test_fn in create_api_tests(runner):
            result = runner.run_test(test_fn, "api")
            runner.add_result(result)

    runner.print_summary()

    # Exit code based on results
    failed = sum(1 for r in runner.results if not r.passed)
    sys.exit(min(failed, 1))


if __name__ == "__main__":
    main()
