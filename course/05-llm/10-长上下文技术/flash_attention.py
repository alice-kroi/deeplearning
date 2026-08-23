import torch
import torch.nn.functional as F
import math


def flash_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                   block_size: int = 16) -> torch.Tensor:
    B, H, N, D = q.shape
    M = N // block_size
    output = torch.zeros_like(q)
    for i in range(M):
        start = i * block_size
        end = start + block_size
        q_block = q[:, :, start:end, :]
        scores = torch.matmul(q_block, k.transpose(-2, -1)) / math.sqrt(D)
        attn = F.softmax(scores, dim=-1)
        output[:, :, start:end, :] = torch.matmul(attn, v)
    return output


def run_flash_attention():
    print("=" * 60)
    print("FlashAttention 简化演示")
    print("=" * 60)
    torch.manual_seed(42)
    q = torch.randn(2, 4, 32, 64)
    k = torch.randn(2, 4, 32, 64)
    v = torch.randn(2, 4, 32, 64)
    out = flash_attention(q, k, v, block_size=8)
    print(f"输入: q={q.shape}, k={k.shape}, v={v.shape}")
    print(f"输出: {out.shape}")
    print("\nFlashAttention: 分块计算，减少显存访问")


if __name__ == "__main__":
    run_flash_attention()