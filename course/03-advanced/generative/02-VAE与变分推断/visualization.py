try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    _HAS_MPL = True
except ImportError:
    _HAS_MPL = False
import torch


def visualize_latent_space(model, data, save_path=None):
    model.eval()
    with torch.no_grad():
        mu, _ = model.encode(data)
        z = mu.numpy()
    plt.figure(figsize=(6, 6))
    plt.scatter(z[:, 0], z[:, 1], alpha=0.5, s=10)
    plt.title('VAE 隐空间分布')
    plt.xlabel('z[0]')
    plt.ylabel('z[1]')
    plt.grid(True)
    if save_path:
        plt.savefig(save_path, dpi=100, bbox_inches='tight')
    else:
        plt.savefig('vae_latent.png', dpi=100, bbox_inches='tight')
    plt.close()


def visualize_reconstruction(model, data, save_path=None):
    model.eval()
    with torch.no_grad():
        recon, _, _ = model(data)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].scatter(data[:, 0], data[:, 1], alpha=0.5, s=10, c='blue')
    axes[0].set_title('原始数据')
    axes[0].grid(True)
    axes[1].scatter(recon[:, 0], recon[:, 1], alpha=0.5, s=10, c='red')
    axes[1].set_title('重建数据')
    axes[1].grid(True)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=100, bbox_inches='tight')
    else:
        plt.savefig('vae_reconstruction.png', dpi=100, bbox_inches='tight')
    plt.close()


if __name__ == "__main__":
    print("=== VAE 可视化工具演示 ===")
    from vae import VAE
    data_dim, hidden, latent_dim = 2, 64, 2
    model = VAE(data_dim, hidden, latent_dim)
    data = torch.randn(100, data_dim)
    visualize_latent_space(model, data, save_path="vae_latent_demo.png")
    print("  隐空间可视化已保存: vae_latent_demo.png")
    visualize_reconstruction(model, data, save_path="vae_recon_demo.png")
    print("  重建可视化已保存: vae_recon_demo.png")