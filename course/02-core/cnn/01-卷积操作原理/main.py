import torch
import torch.nn as nn
from conv2d_manual import manual_conv2d, demo_manual_conv
from pooling import demo_pooling
from receptive_field import (
    compute_receptive_field, compute_rf_per_layer,
    output_size, count_params, compute_flops,
    demo_receptive_field, demo_output_sizes, demo_params_flops,
)


def demo_basic():
    """演示卷积基本操作"""
    print("=" * 60)
    print("【演示1】卷积基本操作")
    print("=" * 60)

    x = torch.randn(1, 3, 32, 32)
    conv = nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1)
    out = conv(x)
    print(f"\n  输入: {x.shape}")
    print(f"  输出: {out.shape}")
    print(f"  参数量: {sum(p.numel() for p in conv.parameters())}")


def demo_stride_padding():
    """演示 stride 和 padding 对输出尺寸的影响"""
    print("\n" + "=" * 60)
    print("【演示2】stride 与 padding")
    print("=" * 60)

    print("\n输出尺寸公式: W_out = ⌊(W + 2p - d(k-1) - 1) / s⌋ + 1\n")

    configs = [
        (32, 3, 1, 0),   # input, kernel, stride, padding
        (32, 3, 1, 1),
        (32, 3, 2, 1),
        (32, 5, 1, 2),
        (32, 3, 2, 0),
    ]

    print(f"  {'输入':>6} {'kernel':>6} {'stride':>6} {'padding':>8} {'输出':>6}")
    print(f"  {'-'*6} {'-'*6} {'-'*6} {'-'*8} {'-'*6}")
    for inp, k, s, p in configs:
        out = output_size(inp, k, s, p)
        print(f"  {inp:6d} {k:6d} {s:6d} {p:8d} {out:6d}")


def demo_cnn_in_action():
    """搭建一个简单 CNN 并做前向传播"""
    print("\n" + "=" * 60)
    print("【演示3】简单 CNN 前向传播")
    print("=" * 60)

    class SimpleCNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv2d(1, 16, 3, padding=1),
                nn.ReLU(),
                nn.MaxPool2d(2),
                nn.Conv2d(16, 32, 3, padding=1),
                nn.ReLU(),
                nn.MaxPool2d(2),
            )
            self.classifier = nn.Sequential(
                nn.Linear(32 * 8 * 8, 64),
                nn.ReLU(),
                nn.Linear(64, 10),
            )

        def forward(self, x):
            x = self.features(x)
            x = x.view(x.size(0), -1)
            x = self.classifier(x)
            return x

    model = SimpleCNN()
    print(f"\n  模型结构:\n{model}")

    x = torch.randn(1, 1, 32, 32)
    out = model(x)
    print(f"\n  输入: {x.shape}")
    print(f"  输出: {out.shape}")
    print(f"  预测类别: {out.argmax(dim=1).item()}")

    total_params = sum(p.numel() for p in model.parameters())
    print(f"  总参数量: {total_params:,}")


def demo_multichannel_conv():
    """演示多通道卷积"""
    print("\n" + "=" * 60)
    print("【演示4】多通道卷积")
    print("=" * 60)

    x = torch.randn(2, 3, 8, 8)
    conv = nn.Conv2d(3, 4, kernel_size=3, stride=1, padding=1)

    out = conv(x)
    print(f"\n  输入: {x.shape} (batch=2, channels=3, H=8, W=8)")
    print(f"  卷积核: {conv.weight.shape} (out_ch=4, in_ch=3, kH=3, kW=3)")
    print(f"  输出: {out.shape} (batch=2, channels=4, H=8, W=8)")
    print(f"  每个输出通道对应一个卷积核，卷积核的通道数必须等于输入通道数")


if __name__ == "__main__":
    demo_manual_conv()
    demo_pooling()
    demo_receptive_field()
    demo_output_sizes()
    demo_params_flops()
    demo_basic()
    demo_stride_padding()
    demo_cnn_in_action()
    demo_multichannel_conv()