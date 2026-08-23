import torch
import torch.nn as nn


def compute_grad_norm(model: nn.Module) -> float:
    total_norm = 0.0
    for p in model.parameters():
        if p.grad is not None:
            param_norm = p.grad.data.norm(2)
            total_norm += param_norm.item() ** 2
    return total_norm ** 0.5


def clip_gradients(model: nn.Module, max_norm: float = 1.0) -> float:
    total_norm = compute_grad_norm(model)
    clip_coef = max_norm / (total_norm + 1e-6)
    if clip_coef < 1.0:
        for p in model.parameters():
            if p.grad is not None:
                p.grad.data.mul_(clip_coef)
    return total_norm


def run_gradient_clip_demo():
    print("=" * 60)
    print("梯度裁剪演示")
    print("=" * 60)

    torch.manual_seed(42)

    model = nn.Sequential(
        nn.Linear(10, 64),
        nn.ReLU(),
        nn.Linear(64, 32),
        nn.ReLU(),
        nn.Linear(32, 1),
    )

    x = torch.randn(8, 10)
    y = torch.randn(8, 1)

    print("测试 1: 正常梯度")
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    loss = nn.MSELoss()(model(x), y)
    loss.backward()
    norm_before = compute_grad_norm(model)
    clip_gradients(model, max_norm=1.0)
    norm_after = compute_grad_norm(model)
    print(f"  裁剪前范数: {norm_before:.4f}")
    print(f"  裁剪后范数: {norm_after:.4f}")

    print("\n测试 2: 模拟梯度爆炸 (大学习率)")
    for p in model.parameters():
        if p.grad is not None:
            p.grad.data *= 100
    norm_big = compute_grad_norm(model)
    clip_gradients(model, max_norm=5.0)
    norm_clipped = compute_grad_norm(model)
    print(f"  爆炸梯度范数: {norm_big:.4f}")
    print(f"  裁剪后范数: {norm_clipped:.4f}")

    print("\n梯度裁剪核心思想：")
    print("  1. 计算所有参数梯度的 L2 范数")
    print("  2. 若超过阈值，按比例缩放所有梯度")
    print("  3. 典型阈值: 1.0")
    print("  4. 不改变梯度方向，只改变大小")


if __name__ == "__main__":
    run_gradient_clip_demo()