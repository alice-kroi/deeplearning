import torch
import torch.nn as nn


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


if __name__ == "__main__":
    print("=== 生成器演示 ===")
    noise_dim, data_dim = 16, 2
    G = Generator(noise_dim, data_dim)
    z = torch.randn(4, noise_dim)
    fake = G(z)
    total_params = sum(p.numel() for p in G.parameters())
    print(f"噪声维度: {noise_dim}, 数据维度: {data_dim}")
    print(f"参数量: {total_params:,}")
    print(f"生成样本形状: {fake.shape}")
    print(f"生成样本示例:\n{fake}")