import torch
import torch.nn as nn
import math
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from scaled_dot_product import scaled_dot_product_attention
from multi_head import MultiHeadAttention, PositionalEncoding
from causal_mask import generate_causal_mask, generate_causal_mask_batch


def demo_scaled_dot_product():
    print("=" * 60)
    print("【1】缩放点积注意力")
    print("=" * 60)
    B, N, D = 2, 4, 8
    Q = torch.randn(B, N, D)
    K = torch.randn(B, N, D)
    V = torch.randn(B, N, D)
    out, attn = scaled_dot_product_attention(Q, K, V)
    print(f"  输入: Q{list(Q.shape)}, K{list(K.shape)}, V{list(V.shape)}")
    print(f"  输出: {list(out.shape)}")
    print(f"  注意力矩阵每行和 ≈ 1: {attn.sum(dim=-1)}")


def demo_multi_head():
    print("\n" + "=" * 60)
    print("【2】多头注意力")
    print("=" * 60)
    d_model, num_heads = 16, 4
    B, N = 2, 6
    x = torch.randn(B, N, d_model)
    mha = MultiHeadAttention(d_model, num_heads)
    out, attn = mha(x)
    print(f"  d_model={d_model}, num_heads={num_heads}, d_k={d_model // num_heads}")
    print(f"  输入: {list(x.shape)}")
    print(f"  输出: {list(out.shape)}")
    print(f"  注意力: {list(attn.shape)}")


def demo_positional_encoding():
    print("\n" + "=" * 60)
    print("【3】正弦位置编码")
    print("=" * 60)
    d_model, max_len = 16, 100
    pe = PositionalEncoding(d_model, max_len)
    x = torch.randn(1, 10, d_model)
    x_pe = pe(x)
    print(f"  位置编码形状: {list(pe.pe.shape)}")
    print(f"  位置编码后形状: {list(x_pe.shape)}")
    print(f"  前3个位置的编码向量(前4维):")
    for i in range(3):
        print(f"    pos {i}: {pe.pe[0, i, :4].tolist()}")


def demo_causal_mask():
    print("\n" + "=" * 60)
    print("【4】因果掩码")
    print("=" * 60)
    N = 5
    mask = generate_causal_mask(N)
    print(f"  因果掩码 ({N}x{N}):")
    print(f"  {mask.tolist()}")
    print(f"  上三角应为0: 最大值 = {mask.triu(1).max().item()}")

    B, H, D = 1, 1, 4
    Q = torch.randn(B, H, N, D)
    K = torch.randn(B, H, N, D)
    V = torch.randn(B, H, N, D)
    mask_batched = generate_causal_mask_batch(B, H, N)
    out, attn = scaled_dot_product_attention(Q, K, V, mask=mask_batched)
    print(f"  掩码后注意力矩阵上三角最大值: {attn[0, 0].triu(1).max().item():.6f}")


def demo_visualization():
    print("\n" + "=" * 60)
    print("【5】可视化")
    print("=" * 60)
    try:
        from visualization import visualize_attention_matrix, visualize_positional_encoding
        d_model, num_heads = 8, 2
        x = torch.randn(1, 4, d_model)
        mha = MultiHeadAttention(d_model, num_heads)
        _, attn = mha(x)
        visualize_attention_matrix(attn[0], save_path="attention_matrix.png")
        pe_layer = PositionalEncoding(d_model=16, max_len=100)
        visualize_positional_encoding(pe_layer.pe, save_path="positional_encoding.png")
    except Exception as e:
        print(f"  可视化跳过 (可能无显示环境): {e}")


def main():
    print("=" * 60)
    print("  注意力机制 — 完整演示")
    print("=" * 60)
    demo_scaled_dot_product()
    demo_multi_head()
    demo_positional_encoding()
    demo_causal_mask()
    demo_visualization()
    print("\n" + "=" * 60)
    print("  所有演示完成！")
    print("=" * 60)


if __name__ == "__main__":
    main()