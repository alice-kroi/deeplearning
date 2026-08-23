import torch
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from generator import Generator
from discriminator import Discriminator
from gan import train_gan


def demo_components():
    print("=" * 60)
    print("【1】生成器与判别器")
    print("=" * 60)
    noise_dim, data_dim = 16, 2
    G = Generator(noise_dim, data_dim)
    D = Discriminator(data_dim)
    z = torch.randn(4, noise_dim)
    fake = G(z)
    score = D(fake)
    print(f"  生成器: 噪声({noise_dim}d) -> 样本({data_dim}d)")
    print(f"  判别器: 样本({data_dim}d) -> 分数(1d)")
    print(f"  生成样本: {fake[0].tolist()}")
    print(f"  判别分数: {score.squeeze().tolist()}")


def main():
    print("=" * 60)
    print("  GAN 原理与训练 — 完整演示")
    print("=" * 60)
    demo_components()

    print("\n" + "=" * 60)
    print("【2】GAN 训练")
    print("=" * 60)
    train_gan()

    print("\n" + "=" * 60)
    print("  所有演示完成！")
    print("=" * 60)


if __name__ == "__main__":
    main()