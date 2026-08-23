import torch
import math


def symmetric_quantize(x: torch.Tensor, bits: int = 8):
    qmin, qmax = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
    abs_max = x.abs().max()
    scale = abs_max / qmax if abs_max > 0 else 1.0
    q = (x / scale).clamp(qmin, qmax).round().to(torch.int8 if bits == 8 else torch.int16)
    return q, scale


def asymmetric_quantize(x: torch.Tensor, bits: int = 8):
    qmin, qmax = 0, (1 << bits) - 1
    xmin, xmax = x.min(), x.max()
    scale = (xmax - xmin) / qmax if xmax > xmin else 1.0
    zero_point = (-xmin / scale).round().clamp(qmin, qmax).int()
    q = (x / scale + zero_point).clamp(qmin, qmax).round().to(torch.uint8)
    return q, scale, zero_point


def dequantize(q: torch.Tensor, scale: float, zero_point: int = 0) -> torch.Tensor:
    return (q.float() - zero_point) * scale


def run_basic_quant():
    print("=" * 60)
    print("基础量化演示")
    print("=" * 60)

    torch.manual_seed(42)
    x = torch.randn(100) * 0.5

    q_sym, s_sym = symmetric_quantize(x, 8)
    q_asym, s_asym, zp = asymmetric_quantize(x, 8)

    err_sym = (x - dequantize(q_sym, s_sym)).abs().max().item()
    err_asym = (x - dequantize(q_asym, s_asym, zp)).abs().max().item()

    print(f"对称量化误差: {err_sym:.6f}")
    print(f"非对称量化误差: {err_asym:.6f}")

    for bits in [8, 4, 2]:
        q, s = symmetric_quantize(x, bits)
        err = (x - dequantize(q, s)).abs().max().item()
        print(f"  {bits}-bit 对称量化: max_err={err:.6f}")

    print("\n量化: float32 → int8/int4/int2，压缩比 4x/8x/16x")


if __name__ == "__main__":
    run_basic_quant()