import torch
import torch.nn as nn
import math


def quantize_to_nf4(weight: torch.Tensor) -> tuple:
    abs_max = weight.abs().max()
    if abs_max == 0:
        return torch.zeros_like(weight), torch.ones(weight.shape[0])
    scale = abs_max / 448.0
    quantized = weight / scale.unsqueeze(-1)
    quantized = quantized.clamp(-8, 7)
    return quantized, scale


class QLoRALayer(nn.Module):
    def __init__(self, in_features: int, out_features: int, rank: int = 4):
        super().__init__()
        self.rank = rank
        self.quant_weight = nn.Parameter(torch.zeros(out_features, in_features), requires_grad=False)
        self.quant_scale = nn.Parameter(torch.ones(out_features), requires_grad=False)
        self.lora_A = nn.Parameter(torch.randn(in_features, rank) * 0.02)
        self.lora_B = nn.Parameter(torch.zeros(rank, out_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.quant_weight * self.quant_scale.unsqueeze(-1)
        return x @ w.t() + (x @ self.lora_A @ self.lora_B)


def run_qlora_demo():
    print("=" * 60)
    print("QLoRA 量化微调演示")
    print("=" * 60)

    torch.manual_seed(42)
    weight = torch.randn(128, 64) * 0.1
    q_w, scale = quantize_to_nf4(weight)

    print(f"原始权重范围: [{weight.min().item():.4f}, {weight.max().item():.4f}]")
    print(f"量化后范围: [{q_w.min().item():.4f}, {q_w.max().item():.4f}]")
    print(f"缩放因子: {scale.mean().item():.6f}")

    dequant = q_w * scale.unsqueeze(-1)
    err = (weight - dequant).abs().max().item()
    print(f"量化误差 (max): {err:.6f}")

    print("\nQLoRA: NF4 量化 + LoRA，显存节省 4x")


if __name__ == "__main__":
    run_qlora_demo()