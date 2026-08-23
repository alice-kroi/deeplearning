import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import sys
import os
try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    HAS_MPL = False

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from forward_process import DiffusionSchedule, SinusoidalTimeEmbedding


class NoiseNet(nn.Module):
    def __init__(self, data_dim, hidden, time_dim=32):
        super().__init__()
        self.time_mlp = nn.Sequential(
            nn.Linear(time_dim, time_dim), nn.ReLU(),
        )
        self.net = nn.Sequential(
            nn.Linear(data_dim + time_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, data_dim),
        )

    def forward(self, x, t_emb):
        t_emb = self.time_mlp(t_emb)
        return self.net(torch.cat([x, t_emb], dim=-1))


def train_diffusion():
    print("=== 扩散模型训练演示 ===")
    data_dim = 2
    hidden = 64
    time_dim = 32
    T = 100
    epochs = 200
    batch_size = 32
    lr = 0.001

    schedule = DiffusionSchedule(T=T)
    time_embed = SinusoidalTimeEmbedding(time_dim)
    model = NoiseNet(data_dim, hidden, time_dim)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"模型参数量: {total_params:,}")

    theta = torch.rand(500) * 2 * 3.14159
    r = 0.5 + torch.rand(500) * 0.5
    data = torch.stack([r * torch.cos(theta), r * torch.sin(theta)], dim=1)

    optimizer = optim.Adam(model.parameters(), lr=lr)
    losses = []

    for epoch in range(epochs):
        idx = torch.randint(0, len(data), (batch_size,))
        x0 = data[idx]
        t = torch.randint(0, T, (batch_size,))
        t_emb = time_embed(t)
        xt, noise = schedule.q_sample(x0, t)
        pred = model(xt, t_emb)
        loss = F.mse_loss(pred, noise)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())

        if (epoch + 1) % 50 == 0:
            print(f"  Epoch {epoch + 1}, Loss: {loss.item():.4f}")

    if HAS_MPL:
        plt.figure(figsize=(8, 4))
        plt.plot(losses, 'b-')
        plt.xlabel('Epoch')
        plt.ylabel('MSE Loss')
        plt.title('扩散模型训练损失')
        plt.grid(True)
        plt.savefig('diffusion_loss.png', dpi=100, bbox_inches='tight')
        print("\n  训练曲线已保存: diffusion_loss.png")
        plt.close()

    print("\n=== 反向去噪采样 ===")
    model.eval()
    with torch.no_grad():
        x = torch.randn(200, data_dim)
        for t in reversed(range(T)):
            t_batch = torch.full((200,), t, dtype=torch.long)
            t_emb = time_embed(t_batch)
            eps = model(x, t_emb)
            beta = schedule.betas[t]
            alpha = schedule.alphas[t]
            alpha_bar = schedule.alpha_bars[t]
            mean = (x - beta / (1 - alpha_bar).sqrt() * eps) / alpha.sqrt()
            if t > 0:
                x = mean + beta.sqrt() * torch.randn_like(x)
            else:
                x = mean
        generated = x.numpy()

    data_np = data.numpy()
    if HAS_MPL:
        plt.figure(figsize=(6, 6))
        plt.scatter(data_np[:, 0], data_np[:, 1], alpha=0.3, label='真实', s=10)
        plt.scatter(generated[:, 0], generated[:, 1], alpha=0.5, label='生成', s=10)
        plt.xlim(-2, 2)
        plt.ylim(-2, 2)
        plt.title('扩散模型生成样本')
        plt.legend()
        plt.grid(True)
        plt.savefig('diffusion_generated.png', dpi=100, bbox_inches='tight')
        print("  生成样本已保存: diffusion_generated.png")
        plt.close()


if __name__ == "__main__":
    train_diffusion()