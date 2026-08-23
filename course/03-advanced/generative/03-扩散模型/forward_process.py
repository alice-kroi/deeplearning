import torch
import torch.nn as nn
import math


class DiffusionSchedule:
    def __init__(self, T=100, beta_start=1e-4, beta_end=0.02):
        self.T = T
        self.betas = torch.linspace(beta_start, beta_end, T)
        self.alphas = 1 - self.betas
        self.alpha_bars = torch.cumprod(self.alphas, dim=0)

    def q_sample(self, x0, t, noise=None):
        if noise is None:
            noise = torch.randn_like(x0)
        sqrt_ab = self.alpha_bars[t].sqrt().view(-1, 1)
        sqrt_1mab = (1 - self.alpha_bars[t]).sqrt().view(-1, 1)
        return sqrt_ab * x0 + sqrt_1mab * noise, noise


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        half_dim = self.dim // 2
        emb = math.log(10000.0) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=t.device) * -emb)
        emb = t.float().unsqueeze(1) * emb.unsqueeze(0)
        return torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)


if __name__ == "__main__":
    print("=== 扩散前向过程演示 ===")
    schedule = DiffusionSchedule(T=100)
    x0 = torch.randn(10, 2)
    print(f"噪声调度: beta 从 {schedule.betas[0]:.4f} 到 {schedule.betas[-1]:.4f}")
    print(f"alpha_bars: [{schedule.alpha_bars[0]:.4f}, ..., {schedule.alpha_bars[-1]:.4f}]")

    for t in [0, 25, 50, 75, 99]:
        xt, noise = schedule.q_sample(x0, t)
        sqrt_ab = schedule.alpha_bars[t].sqrt()
        print(f"  t={t:3d}: alpha_bar={schedule.alpha_bars[t]:.4f}, "
              f"信号系数={sqrt_ab:.4f}, 噪声系数={(1 - schedule.alpha_bars[t]).sqrt():.4f}")

    print("\n=== 时间步嵌入演示 ===")
    time_emb = SinusoidalTimeEmbedding(32)
    t = torch.tensor([0, 50, 99])
    emb = time_emb(t)
    print(f"时间步嵌入形状: {emb.shape}")
    print(f"t=0 嵌入前8维: {emb[0, :8].tolist()}")