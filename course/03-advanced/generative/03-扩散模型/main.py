import torch
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from forward_process import DiffusionSchedule, SinusoidalTimeEmbedding
from reverse_process import NoiseNet, train_diffusion


def demo_components():
    print("=" * 60)
    print("【1】扩散模型组件")
    print("=" * 60)
    T = 100
    schedule = DiffusionSchedule(T=T)
    time_emb = SinusoidalTimeEmbedding(32)
    data_dim, hidden, time_dim = 2, 64, 32
    model = NoiseNet(data_dim, hidden, time_dim)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  噪声调度: T={T}, beta=[{schedule.betas[0]:.4f}, {schedule.betas[-1]:.4f}]")
    print(f"  模型参数量: {total_params:,}")

    x0 = torch.randn(4, data_dim)
    t = torch.tensor([0, 50, 99])
    t_emb = time_emb(t)
    xt, noise = schedule.q_sample(x0[:1], torch.tensor([50]))
    pred = model(xt, time_emb(torch.tensor([50])))
    print(f"  前向加噪: x0->{xt.shape}, t=50")
    print(f"  噪声预测: {pred.shape}")


def main():
    print("=" * 60)
    print("  扩散模型 — 完整演示")
    print("=" * 60)
    demo_components()

    print("\n" + "=" * 60)
    print("【2】扩散模型训练")
    print("=" * 60)
    train_diffusion()

    print("\n" + "=" * 60)
    print("  所有演示完成！")
    print("=" * 60)


if __name__ == "__main__":
    main()