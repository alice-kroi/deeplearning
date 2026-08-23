import torch
import torch.nn.functional as F
import math


def scaled_dot_product_attention(Q, K, V, mask=None):
    d_k = Q.size(-1)
    scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(d_k)
    if mask is not None:
        scores = scores.masked_fill(mask == 0, float('-inf'))
    attn = F.softmax(scores, dim=-1)
    return torch.matmul(attn, V), attn


if __name__ == "__main__":
    print("=== 缩放点积注意力演示 ===")
    B, N, D = 2, 4, 8
    Q = torch.randn(B, N, D)
    K = torch.randn(B, N, D)
    V = torch.randn(B, N, D)
    out, attn = scaled_dot_product_attention(Q, K, V)
    print(f"输入形状: Q={Q.shape}, K={K.shape}, V={V.shape}")
    print(f"输出形状: {out.shape}")
    print(f"注意力矩阵形状: {attn.shape}")
    print(f"注意力矩阵每行和: {attn.sum(dim=-1)}")
    print(f"输出示例（前2个token）:\n{out[0, :2]}")