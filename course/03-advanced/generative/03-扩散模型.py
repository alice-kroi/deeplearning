"""DDPM 扩散模型在合成 2D 数据上的训练与采样演示。
运行：python 03-扩散模型.py
依赖：torch（CPU 即可，秒级运行）
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------- 1. 噪声调度 ----------
class DiffusionSchedule:
    """线性噪声调度：beta 从 beta_start 线性增到 beta_end。"""

    def __init__(self, T=100, beta_start=1e-4, beta_end=0.02):
        self.T = T
        self.betas = torch.linspace(beta_start, beta_end, T)
        self.alphas = 1 - self.betas
        self.alpha_bars = torch.cumprod(self.alphas, dim=0)

    def q_sample(self, x0, t, noise=None):
        """前向加噪：x_t = sqrt(alpha_bar_t) * x0 + sqrt(1-alpha_bar_t) * eps"""
        if noise is None:
            noise = torch.randn_like(x0)
        sqrt_ab = self.alpha_bars[t].sqrt().view(-1, 1)
        sqrt_1mab = (1 - self.alpha_bars[t]).sqrt().view(-1, 1)
        return sqrt_ab * x0 + sqrt_1mab * noise, noise


# ---------- 2. 时间步嵌入 ----------
class TimeEmbedding(nn.Module):
    """把整数时间步编码为向量（可学习嵌入）。"""

    def __init__(self, T, dim):
        super().__init__()
        self.embed = nn.Embedding(T, dim)

    def forward(self, t):
        return self.embed(t)


# ---------- 3. 噪声预测网络 ----------
class NoiseNet(nn.Module):
    def __init__(self, data_dim, hidden, time_dim=16):
        super().__init__()
        self.time_mlp = nn.Sequential(
            nn.Linear(time_dim, time_dim),
            nn.ReLU(),
        )
        self.net = nn.Sequential(
            nn.Linear(data_dim + time_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, data_dim),
        )

    def forward(self, x, t_emb):
        t_emb = self.time_mlp(t_emb)
        return self.net(torch.cat([x, t_emb], dim=-1))


# ---------- 4. 反向去噪采样 ----------
@torch.no_grad()
def sample(model, sched, time_embed, shape, device="cpu"):
    """从纯噪声 xT 出发，迭代去噪 T 步得到 x0。"""
    x = torch.randn(shape, device=device)
    for t in reversed(range(sched.T)):
        t_batch = torch.full((shape[0],), t, dtype=torch.long, device=device)
        t_emb = time_embed(t_batch)
        eps = model(x, t_emb)
        beta = sched.betas[t]
        alpha = sched.alphas[t]
        alpha_bar = sched.alpha_bars[t]
        # 反向均值
        mean = (x - beta / (1 - alpha_bar).sqrt() * eps) / alpha.sqrt()
        if t > 0:
            x = mean + beta.sqrt() * torch.randn_like(x)
        else:
            x = mean
    return x


# ---------- 5. 合成数据 ----------
def make_real_data(n=1024):
    # 两个高斯团
    n1 = n // 2
    a = torch.randn(n1, 2) * 0.3 + torch.tensor([2.0, 2.0])
    b = torch.randn(n - n1, 2) * 0.3 + torch.tensor([-2.0, -2.0])
    return torch.cat([a, b], dim=0)


def main():
    torch.manual_seed(0)
    data_dim = 2
    T = 100
    time_dim = 16
    hidden = 64

    sched = DiffusionSchedule(T=T, beta_start=1e-4, beta_end=0.02)
    time_embed = TimeEmbedding(T, time_dim)
    model = NoiseNet(data_dim, hidden, time_dim)
    opt = torch.optim.Adam(
        list(model.parameters()) + list(time_embed.parameters()), lr=1e-3
    )

    real_data = make_real_data(1024)
    print("=" * 60)
    print("合成真实数据：两个高斯团 (2,2) 与 (-2,-2)")
    print(f"  数据形状: {tuple(real_data.shape)}  均值: {real_data.mean(0).tolist()}")

    print("=" * 60)
    print("前向过程演示：x0 加噪到不同 t")
    x0 = torch.tensor([[2.0, 2.0]])
    for t in [0, 25, 50, 75, 99]:
        torch.manual_seed(42)
        xt, _ = sched.q_sample(x0, torch.tensor([t]))
        print(f"  t={t:3d}  x_t={xt[0].tolist()}  "
              f"alpha_bar={sched.alpha_bars[t].item():.4f}")

    print("=" * 60)
    print("训练 DDPM（预测噪声）")
    batch_size = 128
    n_epochs = 300
    for epoch in range(n_epochs):
        perm = torch.randperm(len(real_data))
        total_loss = 0.0
        n_batch = 0
        for i in range(0, len(real_data), batch_size):
            x0 = real_data[perm[i : i + batch_size]]
            B = x0.size(0)
            # 随机采样时间步
            t = torch.randint(0, T, (B,))
            t_emb = time_embed(t)
            # 前向加噪
            xt, noise = sched.q_sample(x0, t)
            # 预测噪声
            pred = model(xt, t_emb)
            loss = F.mse_loss(pred, noise)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total_loss += loss.item()
            n_batch += 1
        if epoch % 50 == 0 or epoch == n_epochs - 1:
            print(f"  epoch {epoch:3d}  loss={total_loss/n_batch:.5f}")

    print("=" * 60)
    print("从纯噪声采样生成新样本")
    model.eval()
    time_embed.eval()
    gen = sample(model, sched, time_embed, shape=(1000, data_dim))
    print(f"  生成样本均值: {gen.mean(0).tolist()}")
    print(f"  生成样本标准差: {gen.std(0).tolist()}")
    near_a = ((gen - torch.tensor([2.0, 2.0])).norm(dim=1) < 1.5).float().mean().item()
    near_b = (
        (gen - torch.tensor([-2.0, -2.0])).norm(dim=1) < 1.5
    ).float().mean().item()
    print(f"  距 (2,2)  近的比例: {near_a:.3f}")
    print(f"  距 (-2,-2) 近的比例: {near_b:.3f}")

    print("=" * 60)
    print("演示完成 ✓  DDPM 已学会从噪声生成双高斯分布")


if __name__ == "__main__":
    main()
