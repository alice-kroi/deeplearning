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
from encoder import Encoder
from decoder import Decoder


class VAE(nn.Module):
    def __init__(self, data_dim, hidden, latent_dim):
        super().__init__()
        self.encoder = Encoder(data_dim, hidden, latent_dim)
        self.decoder = Decoder(latent_dim, hidden, data_dim)

    def encode(self, x):
        return self.encoder(x)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + std * eps

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return self.decode(z), mu, logvar


def vae_loss(recon_x, x, mu, logvar):
    recon = F.mse_loss(recon_x, x, reduction='sum')
    kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return recon + kl, recon, kl


def generate_data(num_samples=500):
    theta = torch.rand(num_samples) * 2 * 3.14159
    r = 0.5 + torch.rand(num_samples) * 0.5
    x = r * torch.cos(theta)
    y = r * torch.sin(theta)
    return torch.stack([x, y], dim=1)


def train_vae():
    print("=== VAE 训练演示 ===")
    data_dim, hidden, latent_dim = 2, 64, 8
    epochs = 200
    batch_size = 32
    lr = 0.001

    vae = VAE(data_dim, hidden, latent_dim)
    total_params = sum(p.numel() for p in vae.parameters())
    print(f"参数量: {total_params:,}")

    data = generate_data(500)
    optimizer = optim.Adam(vae.parameters(), lr=lr)
    losses, recons, kls = [], [], []

    for epoch in range(epochs):
        idx = torch.randint(0, len(data), (batch_size,))
        batch = data[idx]
        recon_batch, mu, logvar = vae(batch)
        loss, recon, kl = vae_loss(recon_batch, batch, mu, logvar)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
        recons.append(recon.item())
        kls.append(kl.item())

        if (epoch + 1) % 50 == 0:
            print(f"  Epoch {epoch + 1}, Loss: {loss.item():.4f}, "
                  f"Recon: {recon.item():.4f}, KL: {kl.item():.4f}")

    if HAS_MPL:
        plt.figure(figsize=(12, 4))
        plt.subplot(1, 3, 1)
        plt.plot(losses, 'b-')
        plt.xlabel('Epoch')
        plt.title('Total Loss')
        plt.grid(True)

        plt.subplot(1, 3, 2)
        plt.plot(recons, 'g-')
        plt.xlabel('Epoch')
        plt.title('Reconstruction Loss')
        plt.grid(True)

        plt.subplot(1, 3, 3)
        plt.plot(kls, 'r-')
        plt.xlabel('Epoch')
        plt.title('KL Divergence')
        plt.grid(True)

        plt.tight_layout()
        plt.savefig('vae_training.png', dpi=100, bbox_inches='tight')
        print("\n  训练曲线已保存: vae_training.png")
        plt.close()

    vae.eval()
    with torch.no_grad():
        z = torch.randn(200, latent_dim)
        generated = vae.decode(z).numpy()
    data_np = data.numpy()
    if HAS_MPL:
        plt.figure(figsize=(6, 6))
        plt.scatter(data_np[:, 0], data_np[:, 1], alpha=0.3, label='真实', s=10)
        plt.scatter(generated[:, 0], generated[:, 1], alpha=0.5, label='生成', s=10)
        plt.xlim(-2, 2)
        plt.ylim(-2, 2)
        plt.title('VAE 生成样本')
        plt.legend()
        plt.grid(True)
        plt.savefig('vae_generated.png', dpi=100, bbox_inches='tight')
        print("  生成样本已保存: vae_generated.png")
        plt.close()


if __name__ == "__main__":
    train_vae()