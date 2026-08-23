import torch
import torch.nn as nn
import math
from scaled_dot_product import scaled_dot_product_attention


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_k = d_model // num_heads
        self.num_heads = num_heads
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)

    def forward(self, x, mask=None, kv=None):
        B, N, D = x.shape
        Q = self.W_q(x).view(B, N, self.num_heads, self.d_k).transpose(1, 2)
        if kv is None:
            kv = x
        N_kv = kv.size(1)
        K = self.W_k(kv).view(B, N_kv, self.num_heads, self.d_k).transpose(1, 2)
        V = self.W_v(kv).view(B, N_kv, self.num_heads, self.d_k).transpose(1, 2)
        out, attn = scaled_dot_product_attention(Q, K, V, mask)
        out = out.transpose(1, 2).contiguous().view(B, N, D)
        return self.W_o(out), attn


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=1000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]


if __name__ == "__main__":
    print("=== 多头注意力演示 ===")
    d_model, num_heads = 16, 4
    B, N = 2, 6
    x = torch.randn(B, N, d_model)
    mha = MultiHeadAttention(d_model, num_heads)
    out, attn = mha(x)
    print(f"输入形状: {x.shape}")
    print(f"输出形状: {out.shape}")
    print(f"注意力矩阵形状: {attn.shape} (heads={num_heads})")

    print("\n=== 位置编码演示 ===")
    pe = PositionalEncoding(d_model=16, max_len=100)
    x_pos = pe(x)
    print(f"位置编码后形状: {x_pos.shape}")
    print(f"位置编码前3个位置向量(前4维):")
    print(pe.pe[0, :3, :4])