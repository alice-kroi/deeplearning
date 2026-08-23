import torch
import math


def linear_position_interpolation(positions: torch.Tensor, scale: float = 2.0) -> torch.Tensor:
    return positions / scale


def ntk_aware_scaling(positions: torch.Tensor, dim: int, alpha: float = 1.0) -> torch.Tensor:
    scale = alpha * math.log((alpha * positions.max().item() / dim) + 1) / (positions.max().item() / dim)
    return positions * scale


def yarn_scaling(positions: torch.Tensor, original_len: int, target_len: int,
                 dim: int, beta_fast: float = 32, beta_slow: float = 1.0) -> torch.Tensor:
    ratio = target_len / original_len
    if ratio <= 1.0:
        return positions
    scale = 0.0
    for i in range(0, dim, 2):
        beta = beta_fast if i < dim // 4 else beta_slow
        scale += (1 - beta / ratio)
    scale = scale / (dim // 2)
    return positions * scale


def run_position_interpolation():
    print("=" * 60)
    print("位置插值演示")
    print("=" * 60)
    pos = torch.arange(32).float()
    pi = linear_position_interpolation(pos, 2.0)
    print(f"原始位置: {pos[:5].tolist()}")
    print(f"线性插值 (2x): {pi[:5].tolist()}")
    print("\n位置插值: 扩展上下文窗口的关键技术")


if __name__ == "__main__":
    run_position_interpolation()