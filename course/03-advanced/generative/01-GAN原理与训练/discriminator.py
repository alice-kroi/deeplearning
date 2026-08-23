import torch
import torch.nn as nn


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


if __name__ == "__main__":
    print("=== 判别器演示 ===")
    data_dim = 2
    D = Discriminator(data_dim)
    x_real = torch.randn(4, data_dim)
    x_fake = torch.randn(4, data_dim)
    score_real = D(x_real)
    score_fake = D(x_fake)
    total_params = sum(p.numel() for p in D.parameters())
    print(f"数据维度: {data_dim}")
    print(f"参数量: {total_params:,}")
    print(f"真实样本判别分数: {score_real.squeeze().tolist()}")
    print(f"虚假样本判别分数: {score_fake.squeeze().tolist()}")