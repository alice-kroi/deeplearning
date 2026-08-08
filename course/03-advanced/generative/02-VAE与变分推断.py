"""VAE 在合成 2D 数据上的训练演示。
运行：python 02-VAE与变分推断.py
依赖：torch（CPU 即可，秒级运行）
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------- 1. VAE 模型 ----------
class VAE(nn.Module):
    def __init__(self, data_dim, hidden, latent_dim):
        super().__init__()
        # 编码器：x -> (mu, logvar)
        self.encoder = nn.Sequential(
            nn.Linear(data_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        self.fc_mu = nn.Linear(hidden, latent_dim)
        self.fc_logvar = nn.Linear(hidden, latent_dim)
        # 解码器：z -> x
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, data_dim),
        )

    def encode(self, x):
        h = self.encoder(x)
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu, logvar):
        # 重参数化：z = mu + sigma * eps
        std = torch.exp(0.5 * logvar)  # sigma = exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + std * eps

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return self.decode(z), mu, logvar


# ---------- 2. 损失函数 ----------
def vae_loss(recon_x, x, mu, logvar, beta=1.0):
    # 重建项（MSE，sum）
    recon = F.mse_loss(recon_x, x, reduction="sum")
    # KL 项（高斯解析解）
    kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return recon + beta * kl, recon, kl


# ---------- 3. 合成数据 ----------
def make_real_data(n=1024):
    # 两个高斯团
    n1 = n // 2
    a = torch.randn(n1, 2) * 0.3 + torch.tensor([2.0, 2.0])
    b = torch.randn(n - n1, 2) * 0.3 + torch.tensor([-2.0, -2.0])
    return torch.cat([a, b], dim=0)


def main():
    torch.manual_seed(0)
    data_dim = 2
    latent_dim = 2
    hidden = 64

    vae = VAE(data_dim, hidden, latent_dim)
    opt = torch.optim.Adam(vae.parameters(), lr=1e-3)

    real_data = make_real_data(1024)
    print("=" * 60)
    print("合成真实数据：两个高斯团 (2,2) 与 (-2,-2)")
    print(f"  数据形状: {tuple(real_data.shape)}  均值: {real_data.mean(0).tolist()}")

    print("=" * 60)
    print("训练 VAE")
    batch_size = 64
    n_epochs = 300
    for epoch in range(n_epochs):
        perm = torch.randperm(len(real_data))
        total_loss = total_recon = total_kl = 0.0
        n_batch = 0
        for i in range(0, len(real_data), batch_size):
            x = real_data[perm[i : i + batch_size]]
            recon, mu, logvar = vae(x)
            loss, recon_l, kl_l = vae_loss(recon, x, mu, logvar, beta=1.0)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total_loss += loss.item()
            total_recon += recon_l.item()
            total_kl += kl_l.item()
            n_batch += 1
        if epoch % 50 == 0 or epoch == n_epochs - 1:
            print(
                f"  epoch {epoch:3d}  loss={total_loss/n_batch:.2f}  "
                f"recon={total_recon/n_batch:.2f}  kl={total_kl/n_batch:.2f}"
            )

    print("=" * 60)
    print("从隐空间采样生成新样本（z ~ N(0, I)）")
    vae.eval()
    with torch.no_grad():
        z = torch.randn(1000, latent_dim)
        gen = vae.decode(z)
    print(f"  生成样本均值: {gen.mean(0).tolist()}")
    print(f"  生成样本标准差: {gen.std(0).tolist()}")
    near_a = ((gen - torch.tensor([2.0, 2.0])).norm(dim=1) < 1.5).float().mean().item()
    near_b = (
        (gen - torch.tensor([-2.0, -2.0])).norm(dim=1) < 1.5
    ).float().mean().item()
    print(f"  距 (2,2)  近的比例: {near_a:.3f}")
    print(f"  距 (-2,-2) 近的比例: {near_b:.3f}")

    print("=" * 60)
    print("重建测试：x -> encode -> decode")
    with torch.no_grad():
        test = torch.tensor([[2.0, 2.0], [-2.0, -2.0], [0.0, 0.0]])
        recon, mu, logvar = vae(test)
        for i in range(len(test)):
            print(
                f"  原始 {test[i].tolist()}  ->  重建 {recon[i].tolist()}  "
                f"mu={mu[i].tolist()}"
            )

    print("=" * 60)
    print("隐空间插值：z1 与 z2 之间线性插值")
    with torch.no_grad():
        z1 = vae.encode(torch.tensor([[2.0, 2.0]]))[0]
        z2 = vae.encode(torch.tensor([[-2.0, -2.0]]))[0]
        for alpha in [0.0, 0.25, 0.5, 0.75, 1.0]:
            z = (1 - alpha) * z1 + alpha * z2
            x = vae.decode(z)
            print(f"  alpha={alpha:.2f}  z={z[0].tolist()}  ->  x={x[0].tolist()}")

    print("=" * 60)
    print("演示完成 ✓  VAE 已学会生成双高斯分布并支持隐空间插值")


if __name__ == "__main__":
    main()
