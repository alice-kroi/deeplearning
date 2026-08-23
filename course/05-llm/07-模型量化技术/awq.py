import torch


def awq_quantize(weight: torch.Tensor, bits: int = 4, group_size: int = 128):
    out_feat, in_feat = weight.shape
    qmax = (1 << (bits - 1)) - 1
    q_weight = torch.zeros(out_feat, in_feat, dtype=torch.int8)
    scales = []
    for start in range(0, in_feat, group_size):
        end = min(start + group_size, in_feat)
        g = weight[:, start:end]
        s = g.abs().amax() / qmax if g.abs().max() > 0 else torch.tensor(1.0)
        q = (g / s).clamp(-qmax, qmax).round().to(torch.int8)
        q_weight[:, start:end] = q
        scales.append(s.item())
    return q_weight, scales


def smoothquant(weight: torch.Tensor, alpha: float = 0.5):
    w_max = weight.abs().amax(dim=1).clamp(min=1e-8)
    w_min = weight.abs().amin(dim=1).clamp(min=1e-8)
    scales = (w_max.pow(alpha) * w_min.pow(1 - alpha)).unsqueeze(1)
    return weight / scales, scales.squeeze()


def nf4_quantize(weight: torch.Tensor):
    abs_max = weight.abs().amax()
    if abs_max == 0:
        return torch.zeros_like(weight), torch.ones(weight.shape[0])
    scale = abs_max / 448.0
    q = (weight / scale.unsqueeze(-1)).clamp(-8, 7).round()
    return q, scale


def run_all():
    print("=" * 60)
    print("AWQ + SmoothQuant + NF4 演示")
    print("=" * 60)

    torch.manual_seed(42)
    w = torch.randn(128, 256) * 0.1

    q_awq, s_awq = awq_quantize(w, 4, 32)
    err_awq = (w - q_awq.float() * torch.tensor(s_awq).repeat_interleave(32).reshape(128, -1)[:, :256]).abs().max().item()
    print(f"AWQ 误差: {err_awq:.6f}")

    smoothed, scales = smoothquant(w, 0.5)
    print(f"SmoothQuant scales 范围: [{scales.min().item():.4f}, {scales.max().item():.4f}]")

    q_nf4, s_nf4 = nf4_quantize(w)
    print(f"NF4 量化范围: [{q_nf4.min().item()}, {q_nf4.max().item()}]")

    print("\n量化方法: AWQ(分组)、SmoothQuant(平滑)、NF4(正态浮点)")


if __name__ == "__main__":
    run_all()