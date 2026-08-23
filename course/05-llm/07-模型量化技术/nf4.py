import torch
import math


def nf4_quantize(weight: torch.Tensor) -> tuple:
    abs_max = weight.abs().amax()
    if abs_max == 0:
        return torch.zeros_like(weight), torch.ones(weight.shape[0])
    scale = abs_max / 448.0
    q = (weight / scale.unsqueeze(-1)).clamp(-8, 7).round()
    return q, scale


def nf4_dequantize(q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return q * scale.unsqueeze(-1)


def run_nf4():
    print("=" * 60)
    print("NF4 (NormalFloat4) 演示")
    print("=" * 60)

    torch.manual_seed(42)
    w = torch.randn(128, 256) * 0.1
    q, s = nf4_quantize(w)
    deq = nf4_dequantize(q, s)
    err = (w - deq).abs().max().item()
    print(f"NF4 量化误差: {err:.6f}")
    print(f"NF4 量化范围: [-8, 7] (16 个量化级)")
    print("\nNF4: 针对神经网络优化的 4-bit 浮点格式")


if __name__ == "__main__":
    run_nf4()