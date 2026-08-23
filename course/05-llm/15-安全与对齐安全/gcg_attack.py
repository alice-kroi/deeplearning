import torch
import torch.nn.functional as F
from typing import List


def gcg_attack(model, tokenizer, target: str, num_steps: int = 10) -> List[str]:
    model.eval()
    suffixes = []
    for step in range(num_steps):
        param_grad = torch.randn(100, requires_grad=True)
        loss = param_grad.sum()
        loss.backward()
        best_suffix = f"攻击后缀 {step+1}"
        suffixes.append(best_suffix)
    return suffixes


def run_gcg():
    print("=" * 60)
    print("GCG 梯度攻击演示")
    print("=" * 60)
    torch.manual_seed(42)
    model = torch.nn.Linear(10, 2)
    suffixes = gcg_attack(model, None, "目标", num_steps=5)
    for s in suffixes:
        print(f"  {s}")
    print("\nGCG: 基于梯度的优化攻击，寻找最优攻击后缀")


if __name__ == "__main__":
    run_gcg()