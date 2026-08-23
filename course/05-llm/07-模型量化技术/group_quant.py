import torch


def group_quantize(weight: torch.Tensor, group_size: int = 128, bits: int = 4):
    out_features, in_features = weight.shape
    q_weight = torch.zeros_like(weight, dtype=torch.int8)
    scales = []
    qmax = (1 << (bits - 1)) - 1
    for start in range(0, in_features, group_size):
        end = min(start + group_size, in_features)
        group = weight[:, start:end]
        abs_max = group.abs().max()
        scale = abs_max / qmax if abs_max > 0 else 1.0
        q = (group / scale).clamp(-qmax, qmax).round().to(torch.int8)
        q_weight[:, start:end] = q
        scales.append(scale)
    return q_weight, scales


def run_group_quant():
    print("=" * 60)
    print("分组量化演示")
    print("=" * 60)

    torch.manual_seed(42)
    w = torch.randn(64, 256) * 0.1
    q_w, scales = group_quantize(w, group_size=32, bits=4)

    print(f"权重形状: {w.shape}")
    print(f"分组数量: {len(scales)}")
    print(f"前 5 组缩放因子: {[f'{s:.4f}' for s in scales[:5]]}")

    deq = torch.zeros_like(w)
    for i, start in enumerate(range(0, 256, 32)):
        end = min(start + 32, 256)
        deq[:, start:end] = q_w[:, start:end].float() * scales[i]
    err = (w - deq).abs().max().item()
    print(f"分组量化误差: {err:.6f}")

    print("\n分组量化: 每组独立缩放，精度更高")


if __name__ == "__main__":
    run_group_quant()