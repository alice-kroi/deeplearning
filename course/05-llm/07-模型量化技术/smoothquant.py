import torch


def smoothquant_weights(weight: torch.Tensor, alpha: float = 0.5):
    w_max = weight.abs().amax(dim=1).clamp(min=1e-8)
    w_min = weight.abs().amin(dim=1).clamp(min=1e-8)
    scales = (w_max.pow(alpha) * w_min.pow(1 - alpha)).unsqueeze(1)
    return weight / scales, scales.squeeze()


def smoothquant_activations(x: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    return x * scales


def run_smoothquant():
    print("=" * 60)
    print("SmoothQuant 演示")
    print("=" * 60)

    torch.manual_seed(42)
    w = torch.randn(128, 256) * 0.1
    x = torch.randn(32, 128)

    orig = x @ w.t()
    smoothed, scales = smoothquant_weights(w, 0.5)
    x_s = smoothquant_activations(x, scales)
    smooth_out = x_s @ smoothed.t()

    diff = (orig - smooth_out).abs().max().item()
    print(f"输出差异: {diff:.6f}")
    print(f"权重范围变化: [{w.min().item():.4f}→{smoothed.min().item():.4f}, {w.max().item():.4f}→{smoothed.max().item():.4f}]")
    print("\nSmoothQuant: 将激活离群值平滑到权重上")


if __name__ == "__main__":
    run_smoothquant()