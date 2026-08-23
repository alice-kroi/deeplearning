import torch
import torch.nn as nn


class Encoder(nn.Module):
    def __init__(self, data_dim, hidden, latent_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(data_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
        )
        self.fc_mu = nn.Linear(hidden, latent_dim)
        self.fc_logvar = nn.Linear(hidden, latent_dim)

    def forward(self, x):
        h = self.net(x)
        return self.fc_mu(h), self.fc_logvar(h)


if __name__ == "__main__":
    print("=== VAE 编码器演示 ===")
    data_dim, hidden, latent_dim = 2, 64, 8
    enc = Encoder(data_dim, hidden, latent_dim)
    x = torch.randn(4, data_dim)
    mu, logvar = enc(x)
    total_params = sum(p.numel() for p in enc.parameters())
    print(f"输入维度: {data_dim}, 隐变量维度: {latent_dim}")
    print(f"参数量: {total_params:,}")
    print(f"均值 mu 形状: {mu.shape}")
    print(f"对数方差 logvar 形状: {logvar.shape}")
    print(f"mu[0]: {mu[0].tolist()}")
    print(f"logvar[0]: {logvar[0].tolist()}")