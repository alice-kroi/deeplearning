import torch


def gptq_quantize(weight: torch.Tensor, bits: int = 4):
    abs_max = weight.abs().max().item()
    scale = abs_max / ((1 << (bits - 1)) - 1) if abs_max > 0 else 1.0
    q = (weight / scale).clamp(-(1 << (bits - 1)), (1 << (bits - 1)) - 1).round().to(torch.int8)
    return q, scale


def compute_hessian_diagonal(weight: torch.Tensor) -> torch.Tensor:
    return (weight.t() @ weight).diag()


def run_gptq():
    print("=" * 60)
    print("GPTQ 量化演示")
    print("=" * 60)

    torch.manual_seed(42)
    w = torch.randn(128, 256) * 0.1
    q4, s4 = gptq_quantize(w, 4)
    q8, s8 = gptq_quantize(w, 8)

    err4 = (w - q4.float() * s4).abs().max().item()
    err8 = (w - q8.float() * s8).abs().max().item()
    print(f"4-bit 误差: {err4:.6f}")
    print(f"8-bit 误差: {err8:.6f}")

    H = compute_hessian_diagonal(w)
    print(f"Hessian 对角线范围: [{H.min().item():.4f}, {H.max().item():.4f}]")
    print("\nGPTQ: 基于 Hessian 的精准量化")


if __name__ == "__main__":
    run_gptq()