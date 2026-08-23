import torch
import torch.nn as nn
import torch.nn.functional as F
from quantization import symmetric_quantize_int8, per_channel_quantize


def compute_awq_scale(weight: torch.Tensor, bits: int = 4):
    abs_max = weight.abs().amax(dim=1, keepdim=True)
    if abs_max.max() == 0:
        return torch.ones_like(abs_max)
    scale = abs_max / ((1 << (bits - 1)) - 1)
    return scale


def awq_quantize_weight(weight: torch.Tensor, bits: int = 4, group_size: int = 128):
    out_features, in_features = weight.shape
    q_weight = torch.zeros(out_features, in_features, dtype=torch.int8)
    scales_list = []

    for start in range(0, in_features, group_size):
        end = min(start + group_size, in_features)
        group = weight[:, start:end]
        scale = compute_awq_scale(group, bits)
        q_group = torch.round(group / scale).clamp(-(1 << (bits - 1)), (1 << (bits - 1)) - 1)
        q_weight[:, start:end] = q_group.to(torch.int8)
        scales_list.append(scale.squeeze())

    scales = torch.cat(scales_list, dim=0) if len(scales_list) > 0 else torch.tensor([])
    return q_weight, scales


def awq_dequantize(q_weight: torch.Tensor, scales: torch.Tensor, group_size: int = 128):
    out_features, in_features = q_weight.shape
    result = torch.zeros(out_features, in_features)
    for i, start in enumerate(range(0, in_features, group_size)):
        end = min(start + group_size, in_features)
        s = scales[i].item() if i < len(scales) else 1.0
        result[:, start:end] = q_weight[:, start:end].to(torch.float32) * s
    return result


class AWQLinear(nn.Module):
    def __init__(self, in_features: int, out_features: int, bits: int = 4, group_size: int = 128):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.bits = bits
        self.group_size = group_size
        self.register_buffer("q_weight", torch.zeros(out_features, in_features, dtype=torch.int8))
        num_groups = (in_features + group_size - 1) // group_size
        self.register_buffer("scales", torch.zeros(num_groups))
        self.register_buffer("bias", torch.zeros(out_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = torch.zeros(self.out_features, self.in_features)
        for i, start in enumerate(range(0, self.in_features, self.group_size)):
            end = min(start + self.in_features, start + self.group_size)
            end = min(end, self.in_features)
            w[:, start:end] = self.q_weight[:, start:end].to(torch.float32) * self.scales[i]
        return x @ w.t() + self.bias


def run_awq_demo():
    print("=" * 60)
    print("AWQ (Activation-aware Weight Quantization) 演示")
    print("=" * 60)

    torch.manual_seed(42)
    weight = torch.randn(64, 128) * 0.1

    q_w, scales = awq_quantize_weight(weight, bits=4, group_size=32)
    deq = awq_dequantize(q_w, scales, group_size=32)

    err = torch.norm(weight - deq).item()
    print(f"原始权重范围: [{weight.min().item():.4f}, {weight.max().item():.4f}]")
    print(f"AWQ 4-bit 量化误差 L2: {err:.6f}")
    print(f"分组数量: {len(scales)}, 组大小: 32")

    print("\nAWQ 核心思想：")
    print("  1. 按输入通道分组量化（group-wise quantization）")
    print("  2. 每组使用独立的缩放因子，精度更高")
    print("  3. 保持激活为高精度，仅量化权重，兼顾效率与精度")
    print("  4. 适合 LLM 的线性层量化，4-bit 下仍保持较好精度")


if __name__ == "__main__":
    run_awq_demo()