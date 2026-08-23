import torch
import torch.nn as nn
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '01-注意力机制'))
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


class EncoderBlock(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = MultiHeadAttention(d_model, num_heads)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = FeedForward(d_model, d_ff, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        x = x + self.drop(self.attn(self.norm1(x))[0])
        x = x + self.drop(self.ff(self.norm2(x)))
        return x


class MiniBERT(nn.Module):
    def __init__(self, vocab_size, d_model, num_heads, d_ff, num_layers, max_len):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.blocks = nn.ModuleList([
            EncoderBlock(d_model, num_heads, d_ff) for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, idx):
        B, N = idx.shape
        pos = torch.arange(N, device=idx.device).unsqueeze(0)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        for blk in self.blocks:
            x = blk(x)
        return self.head(self.norm(x))


def random_mask(tokens, mask_id, vocab_size, mask_prob=0.15):
    mask = torch.rand_like(tokens.float()) < mask_prob
    masked = tokens.clone()
    masked[mask] = mask_id
    return masked, mask


if __name__ == "__main__":
    print("=== BERT MLM 演示 ===")
    vocab_size = 32
    d_model, num_heads, d_ff, num_layers = 16, 4, 64, 2
    max_len = 16
    model = MiniBERT(vocab_size, d_model, num_heads, d_ff, num_layers, max_len)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"模型参数量: {total_params:,}")

    tokens = torch.randint(1, vocab_size, (2, 8))
    mask_id = vocab_size - 1
    masked_tokens, mask = random_mask(tokens, mask_id, vocab_size)
    print(f"原始tokens: {tokens[0].tolist()}")
    print(f"掩码后tokens: {masked_tokens[0].tolist()}")
    print(f"被掩码位置: {mask[0].tolist()}")

    logits = model(masked_tokens)
    pred = logits.argmax(dim=-1)
    print(f"预测tokens: {pred[0].tolist()}")