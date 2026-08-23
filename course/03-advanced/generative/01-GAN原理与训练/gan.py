import torch
import torch.nn as nn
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
from generator import Generator
from discriminator import Discriminator


def generate_real_data(num_samples=500):
    theta = torch.rand(num_samples) * 2 * 3.14159
    radius = 1.0 + torch.randn(num_samples) * 0.1
    x = radius * torch.cos(theta)
    y = radius * torch.sin(theta)
    return torch.stack([x, y], dim=1)


def train_gan():
    print("=== GAN 训练演示 ===")
    noise_dim = 16
    data_dim = 2
    hidden = 64
    lr = 0.0005
    epochs = 200
    batch_size = 32

    G = Generator(noise_dim, data_dim, hidden)
    D = Discriminator(data_dim, hidden)
    total_g = sum(p.numel() for p in G.parameters())
    total_d = sum(p.numel() for p in D.parameters())
    print(f"生成器参数量: {total_g:,}")
    print(f"判别器参数量: {total_d:,}")

    opt_G = optim.Adam(G.parameters(), lr=lr, betas=(0.5, 0.999))
    opt_D = optim.Adam(D.parameters(), lr=lr, betas=(0.5, 0.999))
    criterion = nn.BCELoss()

    real_data = generate_real_data(500)
    g_losses, d_losses = [], []

    for epoch in range(epochs):
        idx = torch.randint(0, len(real_data), (batch_size,))
        real_batch = real_data[idx]
        real_label = torch.ones(batch_size, 1) * 0.9
        fake_label = torch.zeros(batch_size, 1)

        z = torch.randn(batch_size, noise_dim)
        fake_data = G(z).detach()
        d_loss = (criterion(D(real_batch), real_label) +
                  criterion(D(fake_data), fake_label))
        opt_D.zero_grad()
        d_loss.backward()
        opt_D.step()

        z = torch.randn(batch_size, noise_dim)
        g_loss = criterion(D(G(z)), real_label)
        opt_G.zero_grad()
        g_loss.backward()
        opt_G.step()

        g_losses.append(g_loss.item())
        d_losses.append(d_loss.item())

        if (epoch + 1) % 50 == 0:
            print(f"  Epoch {epoch + 1}, D Loss: {d_loss.item():.4f}, G Loss: {g_loss.item():.4f}")

    if HAS_MPL:
        plt.figure(figsize=(10, 4))
        plt.subplot(1, 2, 1)
        plt.plot(d_losses, 'r-', label='D Loss')
        plt.plot(g_losses, 'b-', label='G Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('GAN 训练损失')
        plt.legend()
        plt.grid(True)

        plt.subplot(1, 2, 2)
        z = torch.randn(200, noise_dim)
        with torch.no_grad():
            fake_samples = G(z).numpy()
        real_np = real_data.numpy()
        plt.scatter(real_np[:, 0], real_np[:, 1], alpha=0.3, label='真实', s=10)
        plt.scatter(fake_samples[:, 0], fake_samples[:, 1], alpha=0.5, label='生成', s=10)
        plt.xlim(-2, 2)
        plt.ylim(-2, 2)
        plt.title('真实 vs 生成样本')
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig('gan_training.png', dpi=100, bbox_inches='tight')
        print("\n  训练结果已保存: gan_training.png")
        plt.close()


if __name__ == "__main__":
    train_gan()