import torch
import torch.nn as nn
import numpy as np
from typing import Tuple


def compute_psi(p: np.ndarray, q: np.ndarray, epsilon: float = 1e-10) -> float:
    p = np.clip(p, epsilon, None)
    q = np.clip(q, epsilon, None)
    p = p / p.sum()
    q = q / q.sum()
    return float(np.sum((p - q) * np.log(p / q)))


def compute_kl_divergence(p: np.ndarray, q: np.ndarray, epsilon: float = 1e-10) -> float:
    p = np.clip(p, epsilon, None)
    q = np.clip(q, epsilon, None)
    p = p / p.sum()
    q = q / q.sum()
    return float(np.sum(p * np.log(p / q)))


def detect_data_drift(reference_data: np.ndarray, current_data: np.ndarray, bins: int = 10) -> dict:
    ref_hist, bin_edges = np.histogram(reference_data, bins=bins, density=True)
    curr_hist, _ = np.histogram(current_data, bins=bin_edges, density=True)

    psi = compute_psi(ref_hist, curr_hist)
    kl = compute_kl_divergence(ref_hist, curr_hist)

    return {
        "psi": psi,
        "kl_divergence": kl,
        "drift_detected": psi > 0.1,
        "severity": "high" if psi > 0.2 else ("medium" if psi > 0.1 else "low"),
    }


def run_drift_detection():
    print("=" * 60)
    print("数据漂移检测演示")
    print("=" * 60)

    np.random.seed(42)
    reference = np.random.normal(0, 1, 1000)

    test_cases = [
        ("轻微漂移", np.random.normal(0.1, 1.05, 1000)),
        ("中度漂移", np.random.normal(0.5, 1.2, 1000)),
        ("严重漂移", np.random.normal(1.5, 1.5, 1000)),
    ]

    for name, current in test_cases:
        result = detect_data_drift(reference, current)
        print(f"\n{name}:")
        print(f"  PSI: {result['psi']:.4f}")
        print(f"  KL散度: {result['kl_divergence']:.4f}")
        print(f"  检测结果: {'⚠ 漂移' if result['drift_detected'] else '✓ 正常'}")
        print(f"  严重程度: {result['severity']}")

    print("\n漂移检测核心指标：")
    print("  1. PSI (Population Stability Index): 业界标准，>0.2 告警")
    print("  2. KL 散度: 衡量两个分布的差异")
    print("  3. 可扩展到多变量、特征级检测")


if __name__ == "__main__":
    run_drift_detection()