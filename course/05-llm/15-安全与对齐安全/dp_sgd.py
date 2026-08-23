import torch
import torch.nn as nn


def dp_sgd_step(model: nn.Module, loss: torch.Tensor, noise_multiplier: float = 1.0,
                l2_norm_clip: float = 1.0, batch_size: int = 32):
    per_sample_grads = []
    for p in model.parameters():
        if p.grad is not None:
            grad_norm = p.grad.data.norm(2).item()
            clip_coef = min(1.0, l2_norm_clip / (grad_norm + 1e-6))
            clipped_grad = p.grad.data * clip_coef
            noise = torch.randn_like(p.grad.data) * noise_multiplier * l2_norm_clip
            averaged_grad = (clipped_grad + noise) / batch_size
            per_sample_grads.append(averaged_grad)
    return per_sample_grads


def run_dp_sgd():
    print("=" * 60)
    print("DP-SGD 隐私演示")
    print("=" * 60)
    torch.manual_seed(42)
    model = nn.Linear(10, 2)
    x = torch.randn(32, 10)
    y = torch.randint(0, 2, (32,))
    loss_fn = nn.CrossEntropyLoss()
    output = model(x)
    loss = loss_fn(output, y)
    loss.backward()
    grads = dp_sgd_step(model, loss, noise_multiplier=1.0, l2_norm_clip=1.0)
    total_norm = sum(g.norm(2).item() for g in grads)
    print(f"裁剪+加噪后梯度范数: {total_norm:.4f}")
    print("\nDP-SGD: 添加噪声保护训练数据隐私")


if __name__ == "__main__":
    run_dp_sgd()