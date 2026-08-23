import torch
import torch.nn as nn
import torch.nn.functional as F


def smoothquant_weights(weight: torch.Tensor, alpha: float = 0.5):
    w_max = weight.abs().amax(dim=0)
    w_min = weight.abs().amin(dim=0)
    w_max = torch.where(w_max > 0, w_max, torch.ones_like(w_max))
    scales = (w_max.pow(alpha) * w_min.pow(1 - alpha)).clamp(min=1e-8)
    smoothed = weight / scales.unsqueeze(0)
    return smoothed, scales


def smoothquant_activations(x: torch.Tensor, scales: torch.Tensor):
    return x * scales


class SmoothQuantLinear(nn.Module):
    def __init__(self, in_features: int, out_features: int, alpha: float = 0.5):
        super().__init__()
        self.alpha = alpha
        self.register_buffer("weight", torch.zeros(out_features, in_features))
        self.register_buffer("bias", torch.zeros(out_features))
        self.register_buffer("smooth_scales", torch.ones(in_features))
        self.register_buffer("w_quant_scale", torch.ones(out_features))

    def fit(self, x_calib: torch.Tensor):
        smoothed, scales = smoothquant_weights(self.weight, self.alpha)
        self.weight = nn.Parameter(smoothed)
        self.smooth_scales = nn.Parameter(scales)
        abs_max = self.weight.abs().amax(dim=1)
        self.w_quant_scale = nn.Parameter(abs_max / 127.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_s = smoothquant_activations(x, self.smooth_scales)
        w = self.weight
        return x_s @ w.t() + self.bias


def run_smoothquant_demo():
    print("=" * 60)
    print("SmoothQuant 演示")
    print("=" * 60)

    torch.manual_seed(42)

    weight = torch.randn(64, 128) * 0.1
    x = torch.randn(32, 128)

    orig_out = x @ weight.t()

    smoothed, scales = smoothquant_weights(weight, alpha=0.5)
    x_scaled = smoothquant_activations(x, scales)
    smooth_out = x_scaled @ smoothed.t()

    diff = (orig_out - smooth_out).abs().max().item()
    print(f"原始输出最大绝对值差异: {diff:.6f}")
    print(f"SmoothQuant 将误差从激活转移到权重")
    print(f"权重范围变化: [{weight.min().item():.4f}, {weight.max().item():.4f}] -> [{smoothed.min().item():.4f}, {smoothed.max().item():.4f}]")
    print(f"缩放因子范围: [{scales.min().item():.4f}, {scales.max().item():.4f}]")

    print("\nSmoothQuant 核心思想：")
    print("  1. 权重易量化（静态），激活难量化（动态范围大）")
    print("  2. 通过对角矩阵 X_s = X * s, W_s = W / s 重排")
    print("  3. 把激活的离群值'平滑'到权重上")
    print("  4. 保持 XW ≈ X_s @ W_s^T，输出几乎不变")


if __name__ == "__main__":
    run_smoothquant_demo()