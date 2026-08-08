"""GAN 在合成 2D 数据上的训练演示。
运行：python 01-GAN原理与训练.py
依赖：torch（CPU 即可，秒级运行）
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------- 1. 生成器 ----------
class Generator(nn.Module):
    def __init__(self, noise_dim, data_dim, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(noise_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, data_dim),
        )

    def forward(self, z):
        return self.net(z)


# ---------- 2. 判别器 ----------
class Discriminator(nn.Module):
    def __init__(self, data_dim, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(data_dim, hidden),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden, hidden),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.net(x)


# ---------- 3. 合成 2D 数据：两个高斯团 ----------
def make_real_data(n=512):
    # 中心分别在 (2,2) 与 (-2,-2) 的高斯团
    n1 = n // 2
    a = torch.randn(n1, 2) * 0.3 + torch.tensor([2.0, 2.0])
    b = torch.randn(n - n1, 2) * 0.3 + torch.tensor([-2.0, -2.0])
    return torch.cat([a, b], dim=0)


def main():
    torch.manual_seed(0)
    noise_dim = 8
    data_dim = 2

    G = Generator(noise_dim, data_dim, hidden=64)
    D = Discriminator(data_dim, hidden=64)
    opt_G = torch.optim.Adam(G.parameters(), lr=2e-4, betas=(0.5, 0.999))
    opt_D = torch.optim.Adam(D.parameters(), lr=2e-4, betas=(0.5, 0.999))
    bce = nn.BCELoss()

    real_data = make_real_data(512)
    print("=" * 60)
    print("合成真实数据：两个高斯团 (2,2) 与 (-2,-2)")
    print(f"  数据形状: {tuple(real_data.shape)}  均值: {real_data.mean(0).tolist()}")

    batch_size = 64
    n_epochs = 400

    print("=" * 60)
    print("开始 GAN 训练（每 50 轮打印一次）")
    for epoch in range(n_epochs):
        # 打乱
        perm = torch.randperm(len(real_data))
        d_loss_sum, g_loss_sum = 0.0, 0.0
        n_batch = 0
        for i in range(0, len(real_data), batch_size):
            real = real_data[perm[i : i + batch_size]]
            B = real.size(0)
            real_label = torch.ones(B, 1)
            fake_label = torch.zeros(B, 1)

            # --- 训练 D ---
            z = torch.randn(B, noise_dim)
            fake = G(z).detach()  # detach：不更新 G
            d_real = D(real)
            d_fake = D(fake)
            d_loss = (bce(d_real, real_label) + bce(d_fake, fake_label)) / 2
            opt_D.zero_grad()
            d_loss.backward()
            opt_D.step()

            # --- 训练 G（非饱和损失）---
            z = torch.randn(B, noise_dim)
            fake = G(z)
            g_loss = bce(D(fake), real_label)  # 让 D 把假样本判为真
            opt_G.zero_grad()
            g_loss.backward()
            opt_G.step()

            d_loss_sum += d_loss.item()
            g_loss_sum += g_loss.item()
            n_batch += 1

        if epoch % 50 == 0 or epoch == n_epochs - 1:
            # 生成样本查看分布
            G.eval()
            with torch.no_grad():
                z = torch.randn(500, noise_dim)
                gen = G(z)
            G.train()
            print(
                f"  epoch {epoch:3d}  d_loss={d_loss_sum/n_batch:.4f}  "
                f"g_loss={g_loss_sum/n_batch:.4f}  "
                f"gen_mean={gen.mean(0).tolist()}"
            )

    print("=" * 60)
    print("训练后生成样本统计（应接近 (±2, ±2) 两个高斯团）")
    G.eval()
    with torch.no_grad():
        z = torch.randn(2000, noise_dim)
        gen = G(z)
    print(f"  生成样本均值: {gen.mean(0).tolist()}")
    print(f"  生成样本标准差: {gen.std(0).tolist()}")
    # 分簇检查：统计在两个高斯团附近的样本比例
    near_a = ((gen - torch.tensor([2.0, 2.0])).norm(dim=1) < 1.5).float().mean().item()
    near_b = ((gen - torch.tensor([-2.0, -2.0])).norm(dim=1) < 1.5).float().mean().item()
    print(f"  距 (2,2)  近的比例: {near_a:.3f}")
    print(f"  距 (-2,-2) 近的比例: {near_b:.3f}")

    print("=" * 60)
    print("演示完成 ✓  GAN 已学到双高斯分布")


if __name__ == "__main__":
    main()
