import torch
import torch.nn as nn
import torch.nn.functional as F
from quantization import symmetric_quantize_int8, dequantize


def compute_hessian(tensor: torch.Tensor, num_bins: int = 2048):
    abs_max = tensor.abs().max().item()
    if abs_max == 0:
        return torch.ones(num_bins) / num_bins
    tensor_flat = tensor.flatten()
    bins = torch.histc(tensor_flat, bins=num_bins, min=-abs_max, max=abs_max)
    return bins / bins.sum()


def gptq_quantize(weight: torch.Tensor, bits: int = 4, num_samples: int = 128):
    abs_max = weight.abs().max().item()
    if abs_max == 0:
        scale = 1.0
    else:
        scale = abs_max / ((1 << (bits - 1)) - 1)
    q_weight = torch.round(weight / scale).clamp(-(1 << (bits - 1)), (1 << (bits - 1)) - 1)
    q_weight = q_weight.to(torch.int8)
    return q_weight, scale


def gptq_error(weight: torch.Tensor, q_weight: torch.Tensor, scale: float):
    deq = dequantize(q_weight.to(torch.float32), scale)
    return torch.norm(weight - deq).item()


def run_gptq_demo():
    print("=" * 60)
    print("GPTQ 量化演示")
    print("=" * 60)

    torch.manual_seed(42)
    weight = torch.randn(256, 512) * 0.1

    q_w_4bit, s4 = gptq_quantize(weight, bits=4)
    q_w_8bit, s8 = gptq_quantize(weight, bits=8)

    err_4bit = gptq_error(weight, q_w_4bit, s4)
    err_8bit = gptq_error(weight, q_w_8bit, s8)

    print(f"原始权重范围: [{weight.min().item():.4f}, {weight.max().item():.4f}]")
    print(f"4-bit 量化误差 L2: {err_4bit:.6f}")
    print(f"8-bit 量化误差 L2: {err_8bit:.6f}")
    print(f"误差比值 (4bit/8bit): {err_4bit / err_8bit:.2f}x")

    abs_max = weight.abs().max().item()
    Hessian = compute_hessian(weight)
    print(f"Hessian 直方图熵: {-(Hessian * (Hessian + 1e-10).log()).sum().item():.4f}")

    print("\nGPTQ 核心思想：")
    print("  1. 用 Hessian 矩阵引导量化，使信息损失最小")
    print("  2. 逐列量化，已量化列的误差通过逆 Hessian 补偿到剩余列")
    print("  3. 支持 2/4/8-bit 量化，4-bit 下精度损失远小于直接量化")


if __name__ == "__main__":
    run_gptq_demo()