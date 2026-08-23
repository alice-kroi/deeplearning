import torch
import torch.nn as nn
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'transformer', '01-注意力机制'))
from multi_head import MultiHeadAttention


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
        self.attn = MultiHeadAttention(d_model, num_heads)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = FeedForward(d_model, d_ff, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        x = x + self.drop(self.attn(self.norm1(x), mask)[0])
        x = x + self.drop(self.ff(self.norm2(x)))
        return x


class SmallGPT(nn.Module):
    def __init__(self, vocab_size, d_model, num_heads, d_ff, num_layers, max_len):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.blocks = nn.ModuleList([
            DecoderBlock(d_model, num_heads, d_ff) for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        self.head.weight = self.tok_emb.weight

    def forward(self, idx):
        B, N = idx.shape
        pos = torch.arange(N, device=idx.device).unsqueeze(0)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        mask = torch.tril(torch.ones(N, N, device=idx.device))
        for blk in self.blocks:
            x = blk(x, mask)
        return self.head(self.norm(x))


if __name__ == "__main__":
    print("=== Small GPT 演示 ===")
    vocab_size = 32
    d_model, num_heads, d_ff, num_layers = 16, 4, 64, 2
    max_len = 16
    model = SmallGPT(vocab_size, d_model, num_heads, d_ff, num_layers, max_len)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"模型参数量: {total_params:,}")
    print(f"词表: {vocab_size}, d_model: {d_model}, 层数: {num_layers}")

    tokens = torch.randint(1, vocab_size, (2, 8))
    logits = model(tokens)
    pred = logits.argmax(dim=-1)
    print(f"输入: {tokens[0].tolist()}")
    print(f"预测: {pred[0].tolist()}")