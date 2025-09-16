#!/usr/bin/env python3
"""
Example usage of optimized Qwen3 8B implementation.

This script demonstrates how to use the heavily optimized nano-vLLM
implementation for maximum Qwen3 8B inference speed.
"""

import os
import time
from nanovllm.optimized_llm import create_optimized_qwen3_llm, OptimizationConfig
from nanovllm import SamplingParams


def main():
    # Example model path - adjust to your Qwen3 8B model location
    model_path = os.path.expanduser("~/huggingface/Qwen3-8B/")

    print("🚀 Nano-vLLM Qwen3 8B Optimization Demo")
    print("=" * 50)

    # Create optimized LLM with all optimizations enabled
    print("Creating optimized Qwen3 8B model...")
    llm = create_optimized_qwen3_llm(
        model_path=model_path,
        enable_all_optimizations=True,
        # You can customize optimization settings:
        enable_quantization=True,
        quantization_bits=8,  # INT8 quantization
        enable_fused_kernels=True,
        compilation_mode="max-autotune"
    )

    # Print optimization status
    print("\nOptimizations applied:")
    stats = llm.get_performance_stats()
    for optimization, enabled in stats["optimizations_enabled"].items():
        status = "✓" if enabled else "✗"
        print(f"  {status} {optimization.replace('_', ' ').title()}")

    print(f"\nMemory usage: {stats['optimized_memory_gb']:.2f} GB")
    print(f"Memory reduction: {stats.get('memory_reduction', 'N/A')}")

    # Test prompts
    test_prompts = [
        "What is the meaning of life?",
        "Explain quantum computing in simple terms.",
        "Write a haiku about artificial intelligence.",
        "What are the benefits of renewable energy?",
        "Describe the process of photosynthesis."
    ]

    # Sampling parameters
    sampling_params = SamplingParams(
        temperature=0.7,
        max_tokens=150,
        top_p=0.9
    )

    print(f"\nRunning inference on {len(test_prompts)} prompts...")
    print("-" * 50)

    # Single prompt test
    print("1. Single prompt test:")
    start_time = time.time()
    outputs = llm.generate(test_prompts[0], sampling_params)
    single_time = time.time() - start_time

    print(f"Prompt: {test_prompts[0]}")
    print(f"Response: {outputs[0]['text'][:100]}...")
    print(f"Time: {single_time:.3f}s")

    # Batch inference test
    print(f"\n2. Batch inference test ({len(test_prompts)} prompts):")
    start_time = time.time()
    batch_outputs = llm.generate(test_prompts, [sampling_params] * len(test_prompts))
    batch_time = time.time() - start_time

    print(f"Batch time: {batch_time:.3f}s")
    print(f"Average per prompt: {batch_time / len(test_prompts):.3f}s")
    print(f"Speedup vs single: {(single_time * len(test_prompts)) / batch_time:.2f}x")

    # Show some responses
    for i, (prompt, output) in enumerate(zip(test_prompts, batch_outputs)):
        print(f"\nPrompt {i+1}: {prompt}")
        print(f"Response: {output['text'][:80]}...")

    # Performance benchmark
    print(f"\n3. Performance benchmark:")
    benchmark_results = llm.benchmark(num_prompts=50, prompt_length=100, max_tokens=100)

    print(f"Benchmark results:")
    print(f"  Prompts: {benchmark_results['num_prompts']}")
    print(f"  Total time: {benchmark_results['total_time']:.3f}s")
    print(f"  Throughput: {benchmark_results['throughput']:.1f} tokens/sec")
    print(f"  Latency per prompt: {benchmark_results['latency_per_prompt']:.3f}s")

    # Show final performance stats
    final_stats = llm.get_performance_stats()
    print(f"\nOverall session stats:")
    print(f"  Total tokens generated: {final_stats['total_tokens_generated']}")
    print(f"  Total inference time: {final_stats['total_inference_time']:.3f}s")
    print(f"  Average throughput: {final_stats['average_throughput']:.1f} tok/s")

    print("\n🎉 Optimization demo completed!")


def compare_with_original():
    """Compare optimized vs original implementation"""
    print("\n" + "=" * 60)
    print("PERFORMANCE COMPARISON")
    print("=" * 60)

    model_path = os.path.expanduser("~/huggingface/Qwen3-8B/")

    # Test prompt
    test_prompt = "Explain machine learning in simple terms."
    sampling_params = SamplingParams(temperature=0.7, max_tokens=100)

    # Original implementation
    print("Testing original nano-vLLM...")
    try:
        from nanovllm import LLM
        original_llm = LLM(model_path, enforce_eager=False)

        start_time = time.time()
        original_output = original_llm.generate([test_prompt], [sampling_params])
        original_time = time.time() - start_time

        print(f"Original time: {original_time:.3f}s")
    except Exception as e:
        print(f"Could not test original implementation: {e}")
        original_time = None

    # Optimized implementation
    print("Testing optimized nano-vLLM...")
    optimized_llm = create_optimized_qwen3_llm(model_path)

    start_time = time.time()
    optimized_output = optimized_llm.generate([test_prompt], [sampling_params])
    optimized_time = time.time() - start_time

    print(f"Optimized time: {optimized_time:.3f}s")

    # Compare
    if original_time:
        speedup = original_time / optimized_time
        print(f"\nSpeedup: {speedup:.2f}x faster! 🚀")
    else:
        print("\nOptimized implementation ready for use! 🚀")


def advanced_example():
    """Advanced usage example with custom configurations"""
    print("\n" + "=" * 60)
    print("ADVANCED OPTIMIZATION EXAMPLE")
    print("=" * 60)

    model_path = os.path.expanduser("~/huggingface/Qwen3-8B/")

    # Custom optimization configuration
    custom_config = OptimizationConfig(
        enable_quantization=True,
        quantization_bits=8,
        enable_fused_kernels=True,
        enable_memory_optimization=True,
        enable_compilation=True,
        compilation_mode="max-autotune",
        kv_cache_block_size=512,  # Optimized for Qwen3 8B
    )

    # Create LLM with custom config
    llm = create_optimized_qwen3_llm(
        model_path=model_path,
        enable_all_optimizations=True,
        **custom_config.__dict__
    )

    # Advanced generation with different sampling strategies
    prompts = [
        "Write a creative story about a robot.",
        "Explain the theory of relativity.",
        "Create a recipe for chocolate cake."
    ]

    # Different sampling parameters for different prompts
    sampling_configs = [
        SamplingParams(temperature=0.9, top_p=0.95, max_tokens=200),  # Creative
        SamplingParams(temperature=0.3, top_p=0.8, max_tokens=150),   # Factual
        SamplingParams(temperature=0.5, top_p=0.9, max_tokens=180),   # Balanced
    ]

    print("Generating with different sampling strategies...")
    outputs = llm.generate(prompts, sampling_configs)

    for i, (prompt, output, params) in enumerate(zip(prompts, outputs, sampling_configs)):
        print(f"\nPrompt {i+1} (temp={params.temperature}):")
        print(f"  {prompt}")
        print(f"  Response: {output['text'][:100]}...")

    # Save optimized model for future use
    save_path = "/tmp/optimized_qwen3_8b.pt"
    llm.save_optimized_model(save_path)
    print(f"\nOptimized model saved to: {save_path}")


if __name__ == "__main__":
    main()

    # Uncomment to run additional examples
    # compare_with_original()
    # advanced_example()