import math
from typing import Tuple


def chinchilla_optimal_params(compute_flops: float) -> float:
    return 0.5 * (compute_flops / 6.0) ** 0.5


def chinchilla_optimal_tokens(compute_flops: float) -> float:
    return 0.5 * (compute_flops / 6.0) ** 0.5


def compute_training_flops(num_params: int, num_tokens: int) -> float:
    return 6.0 * num_params * num_tokens


def estimate_training_time(
    num_params: int,
    num_tokens: int,
    gpu_tflops: float = 312.0,
    num_gpus: int = 8,
    utilization: float = 0.45,
) -> float:
    flops = compute_training_flops(num_params, num_tokens)
    flops_per_second = gpu_tflops * 1e12 * num_gpus * utilization
    return flops / flops_per_second


def run_chinchilla_demo():
    print("=" * 60)
    print("Chinchilla 法则演示")
    print("=" * 60)

    configs = [
        ("7B", 7e9, 1.4e12),
        ("13B", 13e9, 2.6e12),
        ("70B", 70e9, 1.4e13),
    ]

    print("Chinchilla 最优配比 (D/N ≈ 20):")
    print(f"{'模型':<10} {'参数量':>12} {'Token 数':>12} {'D/N 比':>8} {'训练 FLOPs':>15}")
    print("-" * 60)

    for name, params, tokens in configs:
        ratio = tokens / params
        flops = compute_training_flops(params, tokens)
        print(f"{name:<10} {params:>12,.0f} {tokens:>12,.0f} {ratio:>8.1f} {flops:>15,.0f}")

    print("\n计算最优预测:")
    for name, params, _ in configs:
        opt_tokens = params * 20
        opt_flops = compute_training_flops(params, opt_tokens)
        print(f"  {name}: 参数={params/1e9:.0f}B, 最优 token={opt_tokens/1e12:.1f}T, FLOPs={opt_flops/1e23:.1f}e23")

    print("\n训练时间估算 (8×A100 40GB):")
    for name, params, tokens in configs:
        hours = estimate_training_time(params, tokens) / 3600
        print(f"  {name}: {hours:.1f} 小时")

    print("\nChinchilla 法则要点：")
    print("  1. 计算最优: D/N ≈ 20")
    print("  2. N ∝ C^0.5, D ∝ C^0.5")
    print("  3. 过度训练小模型在推理预算下更优")
    print("  4. 公式: FLOPs ≈ 6ND (前向+反向)")


if __name__ == "__main__":
    run_chinchilla_demo()