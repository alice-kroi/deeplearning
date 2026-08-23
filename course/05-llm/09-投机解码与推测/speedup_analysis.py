import time
import torch


def analyze_speedup(target_time: float, draft_time: float, num_spec: int,
                     acceptance_rate: float) -> dict:
    speedup = 1 + num_spec * acceptance_rate
    return {
        "target_time_ms": target_time * 1000,
        "draft_time_ms": draft_time * 1000,
        "acceptance_rate": acceptance_rate,
        "theoretical_speedup": speedup,
        "effective_speedup": target_time / (draft_time + target_time / speedup),
    }


def run_speedup_analysis():
    print("=" * 60)
    print("加速分析演示")
    print("=" * 60)
    configs = [
        (1, 0.8), (2, 0.7), (4, 0.6), (8, 0.5),
    ]
    print(f"{'推测长度':>10} {'接受率':>10} {'理论加速':>10}")
    print("-" * 35)
    for n, rate in configs:
        speedup = 1 + n * rate
        print(f"{n:>10} {rate:>10.2f} {speedup:>10.2f}x")
    print("\n推测解码: 接受率越高，加速比越大")


if __name__ == "__main__":
    run_speedup_analysis()