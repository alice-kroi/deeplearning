import torch
import torch.nn as nn
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


class BaseModel(nn.Module):
    def __init__(self, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(10, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Linear(hidden // 2, 3),
        )

    def forward(self, x):
        return self.net(x)


def compare_model_sizes():
    print("=" * 60)
    print("模型大小对比")
    print("=" * 60)

    configs = [
        ("小模型 (32)", 32),
        ("中模型 (128)", 128),
        ("大模型 (256)", 256),
    ]

    print(f"{'模型':<20} {'参数量':>10} {'FP32 (KB)':>12} {'INT8 (KB)':>12} {'压缩比':>8}")
    print("-" * 65)

    for name, hidden in configs:
        model = BaseModel(hidden)
        total = sum(p.numel() for p in model.parameters())
        fp32_kb = total * 4 / 1024
        int8_kb = total * 1 / 1024
        ratio = fp32_kb / int8_kb
        print(f"{name:<20} {total:>10,} {fp32_kb:>12.1f} {int8_kb:>12.1f} {ratio:>7.1f}x")

    print("\n实际部署中还需考虑：")
    print("  1. 模型结构对推理速度的影响（层数、连接方式）")
    print("  2. 硬件对不同精度的支持（如 ARM NEON 加速 INT8）")
    print("  3. 内存带宽限制（大模型可能带宽受限）")
    print("  4. 预处理/后处理开销")


def run_size_comparison():
    compare_model_sizes()


if __name__ == "__main__":
    run_size_comparison()