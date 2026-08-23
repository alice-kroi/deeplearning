import math
from typing import List


def pass_at_k(n: int, k: int, c: int) -> float:
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def run_pass_at_k():
    print("=" * 60)
    print("pass@k 无偏估计器演示")
    print("=" * 60)
    n = 100
    for k in [1, 5, 10, 50]:
        c_values = [100, 90, 80, 70]
        for c in c_values:
            if k <= n:
                pk = pass_at_k(n, k, c)
                print(f"  n={n}, k={k}, c={c}: pass@k={pk:.4f}")
                break
    print("\npass@k: 代码生成评估指标")


if __name__ == "__main__":
    run_pass_at_k()