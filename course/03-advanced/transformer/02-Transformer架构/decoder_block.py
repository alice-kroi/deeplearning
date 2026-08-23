import torch
import torch.nn as nn
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '01-注意力机制'))
from multi_head import MultiHeadAttention
from causal_mask import generate_causal_mask


class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )

    def forward(self, x):
        return self.net(x)


class DecoderBlock(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = MultiHeadAttention(d_model, num_heads)
        self.norm2 = nn.LayerNorm(d_model)
        self.cross_attn = MultiHeadAttention(d_model, num_heads)
        self.norm3 = nn.LayerNorm(d_model)
        self.ff = FeedForward(d_model, d_ff, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, enc_out):
        N = x.size(1)
        causal_mask = generate_causal_mask(N).to(x.device)
        x = x + self.drop(self.self_attn(self.norm1(x), mask=causal_mask)[0])
        x = x + self.drop(self.cross_attn(self.norm2(x), kv=enc_out)[0])
        x = x + self.drop(self.ff(self.norm3(x)))
        return x


if __name__ == "__main__":
    print("=== Decoder Block 演示 ===")
    d_model, num_heads, d_ff = 16, 4, 64
    B, N_dec, N_enc = 2, 5, 6
    x = torch.randn(B, N_dec, d_model)
    enc_out = torch.randn(B, N_enc, d_model)
    block = DecoderBlock(d_model, num_heads, d_ff)
    out = block(x, enc_out)
    print(f"解码器输入形状: {x.shape}")
    print(f"编码器输出形状: {enc_out.shape}")
    print(f"解码器输出形状: {out.shape}")