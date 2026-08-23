import torch
import torch.nn as nn


class Decoder(nn.Module):
    def __init__(self, latent_dim, hidden, data_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, data_dim),
        )

    def forward(self, z):
        return self.net(z)


if __name__ == "__main__":
    print("=== VAE 解码器演示 ===")
    latent_dim, hidden, data_dim = 8, 64, 2
    dec = Decoder(latent_dim, hidden, data_dim)
    z = torch.randn(4, latent_dim)
    x_recon = dec(z)
    total_params = sum(p.numel() for p in dec.parameters())
    print(f"隐变量维度: {latent_dim}, 输出维度: {data_dim}")
    print(f"参数量: {total_params:,}")
    print(f"输入 z 形状: {z.shape}")
    print(f"重建输出形状: {x_recon.shape}")