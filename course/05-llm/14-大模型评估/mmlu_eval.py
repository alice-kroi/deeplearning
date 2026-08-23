import torch
from typing import List, Tuple
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def bootstrap_ci(samples: List[float], n_bootstrap: int = 10000, ci_level: float = 0.95) -> Tuple[float, float]:
    import numpy as np
    samples = np.array(samples)
    bootstrap_means = []
    for _ in range(n_bootstrap):
        resample = np.random.choice(samples, size=len(samples), replace=True)
        bootstrap_means.append(resample.mean())
    bootstrap_means.sort()
    alpha = 1 - ci_level
    lower = bootstrap_means[int(alpha / 2 * n_bootstrap)]
    upper = bootstrap_means[int((1 - alpha / 2) * n_bootstrap)]
    return lower, upper


def run_mmlu():
    print("=" * 60)
    print("MMLU 风格评估 + Bootstrap CI")
    print("=" * 60)
    torch.manual_seed(42)
    n_questions = 100
    correct = [torch.randint(0, 2, (1,)).item() for _ in range(n_questions)]
    accuracy = sum(correct) / n_questions
    lower, upper = bootstrap_ci([float(c) for c in correct])
    print(f"准确率: {accuracy:.4f}")
    print(f"95% 置信区间: [{lower:.4f}, {upper:.4f}]")
    print("\nMMLU: 多任务语言理解评估基准")


if __name__ == "__main__":
    run_mmlu()