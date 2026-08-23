try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    _HAS_MPL = True
except ImportError:
    _HAS_MPL = False
import torch
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from forward_process import DiffusionSchedule


def visualize_forward_noising(save_path=None):
    schedule = DiffusionSchedule(T=100)
    x0 = torch.randn(1, 2)
    fig, axes = plt.subplots(2, 5, figsize=(15, 6))
    axes = axes.flatten()
    axes[0].scatter(x0[:, 0], x0[:, 1], s=50, c='blue')
    axes[0].set_title('t=0 (原始)')
    axes[0].set_xlim(-3, 3)
    axes[0].set_ylim(-3, 3)
    axes[0].grid(True)
    for i, t in enumerate([10, 25, 50, 75, 90, 99]):
        xt, _ = schedule.q_sample(x0, t)
        axes[i + 1].scatter(xt[:, 0], xt[:, 1], s=50, c='red')
        axes[i + 1].set_title(f't={t}')
        axes[i + 1].set_xlim(-3, 3)
        axes[i + 1].set_ylim(-3, 3)
        axes[i + 1].grid(True)
    fig.suptitle('扩散前向过程：逐步加噪')
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=100, bbox_inches='tight')
    else:
        plt.savefig('forward_noising.png', dpi=100, bbox_inches='tight')
    plt.close()


def visualize_alpha_bars(save_path=None):
    schedule = DiffusionSchedule(T=100)
    plt.figure(figsize=(8, 4))
    plt.plot(schedule.alpha_bars.numpy(), 'b-', label='alpha_bars')
    plt.plot(schedule.alphas.numpy(), 'r--', label='alphas')
    plt.plot(schedule.betas.numpy(), 'g-', label='betas')
    plt.xlabel('时间步 t')
    plt.title('扩散噪声调度')
    plt.legend()
    plt.grid(True)
    if save_path:
        plt.savefig(save_path, dpi=100, bbox_inches='tight')
    else:
        plt.savefig('diffusion_schedule.png', dpi=100, bbox_inches='tight')
    plt.close()


if __name__ == "__main__":
    print("=== 扩散模型可视化演示 ===")
    visualize_forward_noising(save_path="forward_noising_demo.png")
    print("  前向加噪过程已保存: forward_noising_demo.png")
    visualize_alpha_bars(save_path="diffusion_schedule_demo.png")
    print("  噪声调度已保存: diffusion_schedule_demo.png")