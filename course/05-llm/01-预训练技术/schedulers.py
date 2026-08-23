import torch
import math
from typing import List


def get_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_steps: int,
    min_lr_ratio: float = 0.01,
):
    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        progress = min(progress, 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def get_linear_warmup_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_steps: int,
):
    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        return max(0.0, 1.0 - (step - warmup_steps) / max(1, total_steps - warmup_steps))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def plot_lr_schedule():
    import torch.nn as nn

    model = nn.Linear(10, 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    scheduler = get_warmup_cosine_scheduler(optimizer, total_steps=1000, warmup_steps=100)

    lrs = []
    for step in range(1000):
        optimizer.step()
        scheduler.step()
        lrs.append(scheduler.get_last_lr()[0])

    print(f"学习率调度:")
    print(f"  初始 LR: {lrs[0]:.6f}")
    print(f"  峰值 LR: {max(lrs):.6f}")
    print(f"  最终 LR: {lrs[-1]:.6f}")
    print(f"  100 步时 LR: {lrs[99]:.6f}")
    print(f"  500 步时 LR: {lrs[499]:.6f}")

    print("\nWarmup + Cosine 核心思想：")
    print("  1. 线性升温: 防止训练初期不稳定")
    print("  2. 余弦衰减: 平滑收敛到极小 LR")
    print("  3. 退火阶段: 高质数据 + 低 LR 收尾")


def run_schedulers_demo():
    print("=" * 60)
    print("学习率调度器演示")
    print("=" * 60)
    plot_lr_schedule()


if __name__ == "__main__":
    run_schedulers_demo()