import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from conv2d_manual import manual_conv2d
from receptive_field import compute_rf_per_layer


def plot_conv_visualization():
    """
    可视化卷积操作过程
    """
    x = torch.tensor([[[[1., 2., 3., 0.],
                        [0., 1., 2., 3.],
                        [3., 0., 1., 2.],
                        [2., 3., 0., 1.]]]])

    kernel = torch.tensor([[[[-1., 0., 1.],
                             [-1., 0., 1.],
                             [-1., 0., 1.]]]])

    out = manual_conv2d(x, kernel, stride=1, padding=0)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))

    axes[0].imshow(x.squeeze(), cmap="gray", aspect="equal")
    axes[0].set_title("输入 (4×4)")
    axes[0].axis("off")

    axes[1].imshow(kernel.squeeze(), cmap="RdBu", aspect="equal")
    axes[1].set_title("卷积核 (3×3)")
    axes[1].axis("off")

    axes[2].imshow(out.squeeze(), cmap="gray", aspect="equal")
    axes[2].set_title("输出 (2×2)")
    axes[2].axis("off")

    plt.suptitle("卷积操作可视化", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig("conv_visualization.png", dpi=100, bbox_inches="tight")
    print("卷积可视化已保存为 conv_visualization.png")
    plt.close()


def plot_receptive_field_growth():
    """
    可视化感受野随网络深度增长
    """
    # 不同配置下感受野增长
    configs = [
        ("3×3 卷积 (stride=1)", [(3, 1, 1)] * 10),
        ("3×3 卷积 + MaxPool", [(3, 1, 1), (2, 2, 0)] * 5),
    ]

    plt.figure(figsize=(10, 6))

    for name, layers in configs:
        results = compute_rf_per_layer(layers)
        layer_indices = [r[0] for r in results]
        rf_values = [r[1] for r in results]
        plt.plot(layer_indices, rf_values, marker="o", linewidth=2, label=name)

    plt.xlabel("网络层")
    plt.ylabel("感受野大小")
    plt.title("感受野随网络深度增长")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("receptive_field_growth.png", dpi=100)
    print("感受野增长图已保存为 receptive_field_growth.png")
    plt.close()


def plot_pooling_comparison():
    """
    对比 Max Pooling 和 Average Pooling
    """
    x = torch.randn(1, 1, 8, 8)

    max_pool = nn.MaxPool2d(kernel_size=2, stride=2)
    avg_pool = nn.AvgPool2d(kernel_size=2, stride=2)

    x_pooled_max = max_pool(x)
    x_pooled_avg = avg_pool(x)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))

    axes[0].imshow(x.squeeze(), cmap="gray")
    axes[0].set_title("原始输入")
    axes[0].axis("off")

    axes[1].imshow(x_pooled_max.squeeze(), cmap="gray")
    axes[1].set_title("Max Pooling")
    axes[1].axis("off")

    axes[2].imshow(x_pooled_avg.squeeze(), cmap="gray")
    axes[2].set_title("Average Pooling")
    axes[2].axis("off")

    plt.suptitle("池化对比", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig("pooling_comparison.png", dpi=100, bbox_inches="tight")
    print("池化对比图已保存为 pooling_comparison.png")
    plt.close()


if __name__ == "__main__":
    plot_conv_visualization()
    plot_receptive_field_growth()
    plot_pooling_comparison()