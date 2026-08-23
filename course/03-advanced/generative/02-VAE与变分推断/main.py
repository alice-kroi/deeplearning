import torch
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from encoder import Encoder
from decoder import Decoder
from vae import VAE, train_vae


def demo_components():
    print("=" * 60)
    print("【1】VAE 组件")
    print("=" * 60)
    data_dim, hidden, latent_dim = 2, 64, 8
    enc = Encoder(data_dim, hidden, latent_dim)
    dec = Decoder(latent_dim, hidden, data_dim)
    x = torch.randn(4, data_dim)
    mu, logvar = enc(x)
    print(f"  编码器: {data_dim}d -> mu({latent_dim}d), logvar({latent_dim}d)")
    print(f"  解码器: {latent_dim}d -> {data_dim}d")
    print(f"  mu[0]: {mu[0].tolist()}")

    z = torch.randn(4, latent_dim)
    x_recon = dec(z)
    print(f"  重建输出: {x_recon[0].tolist()}")


def main():
    print("=" * 60)
    print("  VAE 与变分推断 — 完整演示")
    print("=" * 60)
    demo_components()

    print("\n" + "=" * 60)
    print("【2】VAE 训练")
    print("=" * 60)
    train_vae()

    print("\n" + "=" * 60)
    print("  所有演示完成！")
    print("=" * 60)


if __name__ == "__main__":
    main()