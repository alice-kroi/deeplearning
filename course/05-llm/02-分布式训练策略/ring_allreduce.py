import torch
import torch.nn as nn
import math
from typing import List


def ring_allreduce_bandwidth(num_elements: int, num_gpus: int, network_bw_gbps: float = 25.0) -> float:
    element_bytes = 4
    total_bytes = num_elements * element_bytes
    ring_steps = 2 * (num_gpus - 1)
    per_ring_bytes = total_bytes / num_gpus
    bandwidth = network_bw_gbps * 1e9 / 8
    time_seconds = ring_steps * per_ring_bytes / bandwidth
    return time_seconds * 1000


def ring_allreduce_elements(num_gpus: int, elements_per_gpu: int) -> int:
    return 2 * (num_gpus - 1) * elements_per_gpu


def run_ring_allreduce_demo():
    print("=" * 60)
    print("Ring AllReduce 带宽分析")
    print("=" * 60)

    configs = [
        (8, 256 * 1024 * 1024, 25.0),
        (16, 256 * 1024 * 1024, 25.0),
        (32, 256 * 1024 * 1024, 100.0),
        (64, 256 * 1024 * 1024, 100.0),
    ]

    print("Ring AllReduce 通信时间估算:")
    print(f"{'GPU数':<8} {'每GPU数据':>12} {'网络(Gbps)':>12} {'AllReduce(ms)':>14}")
    print("-" * 50)

    for gpus, elements, bw in configs:
        time_ms = ring_allreduce_bandwidth(elements, gpus, bw)
        data_gb = elements * 4 / 1024**3
        print(f"{gpus:<8} {data_gb:>10.2f}GB {bw:>12.1f} {time_ms:>14.1f}")

    print("\nRing AllReduce 核心思想：")
    print("  1. 分 N-1 步: reduce-scatter + all-gather")
    print("  2. 每步通信量: 2(N-1)/N × 数据量")
    print("  3. 与数据量成正比，与 GPU 数弱相关")
    print("  4. 适合大规模分布式训练")


if __name__ == "__main__":
    run_ring_allreduce_demo()