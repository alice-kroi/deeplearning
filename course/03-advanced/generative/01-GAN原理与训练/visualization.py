try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    _HAS_MPL = True
except ImportError:
    _HAS_MPL = False
import torch


def visualize_gan_training(g_losses, d_losses, save_path=None):
    plt.figure(figsize=(10, 4))
    plt.plot(d_losses, 'r-', label='D Loss', alpha=0.7)
    plt.plot(g_losses, 'b-', label='G Loss', alpha=0.7)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('GAN 训练损失曲线')
    plt.legend()
    plt.grid(True)
    if save_path:
        plt.savefig(save_path, dpi=100, bbox_inches='tight')
    else:
        plt.savefig('gan_losses.png', dpi=100, bbox_inches='tight')
    plt.close()


def visualize_samples(real_data, fake_data, save_path=None):
    plt.figure(figsize=(6, 6))
    plt.scatter(real_data[:, 0], real_data[:, 1], alpha=0.3, label='真实', s=10)
    plt.scatter(fake_data[:, 0], fake_data[:, 1], alpha=0.5, label='生成', s=10)
    plt.xlim(-2, 2)
    plt.ylim(-2, 2)
    plt.title('真实 vs 生成样本分布')
    plt.legend()
    plt.grid(True)
    if save_path:
        plt.savefig(save_path, dpi=100, bbox_inches='tight')
    else:
        plt.savefig('gan_samples.png', dpi=100, bbox_inches='tight')
    plt.close()


if __name__ == "__main__":
    print("=== GAN 可视化工具演示 ===")
    losses_g = torch.randn(100).cumsum(-1).tolist()
    losses_d = torch.randn(100).cumsum(-1).tolist()
    visualize_gan_training(losses_g, losses_d, save_path="gan_losses_demo.png")
    print("  损失曲线已保存: gan_losses_demo.png")

    real = torch.randn(100, 2)
    fake = torch.randn(100, 2)
    visualize_samples(real, fake, save_path="gan_samples_demo.png")
    print("  样本分布已保存: gan_samples_demo.png")