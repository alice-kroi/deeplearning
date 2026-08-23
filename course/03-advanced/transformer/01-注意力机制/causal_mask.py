import torch
import math


def generate_causal_mask(seq_len):
    mask = torch.tril(torch.ones(seq_len, seq_len))
    return mask


def generate_causal_mask_batch(B, num_heads, seq_len):
    mask = torch.tril(torch.ones(seq_len, seq_len))
    mask = mask.unsqueeze(0).unsqueeze(0)
    mask = mask.expand(B, num_heads, seq_len, seq_len)
    return mask


if __name__ == "__main__":
    print("=== 因果掩码演示 ===")
    N = 5
    mask = generate_causal_mask(N)
    print(f"因果掩码 ({N}x{N}):")
    print(mask)

    print("\n=== 因果掩码在注意力中的应用 ===")
    from scaled_dot_product import scaled_dot_product_attention
    B, H, D = 1, 1, 4
    Q = torch.randn(B, H, N, D)
    K = torch.randn(B, H, N, D)
    V = torch.randn(B, H, N, D)
    mask_batched = generate_causal_mask_batch(B, H, N)
    out, attn = scaled_dot_product_attention(Q, K, V, mask=mask_batched)
    print(f"掩码后注意力矩阵（上三角应为0）:")
    print(attn[0, 0])
    print(f"上三角最大值: {attn[0, 0].triu(1).max().item():.6f}")