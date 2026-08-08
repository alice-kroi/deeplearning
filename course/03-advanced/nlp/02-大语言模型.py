"""大语言模型演示：小 GPT 训练 + 三种解码策略对比。
运行：python 02-大语言模型.py
依赖：torch（CPU 即可，秒级运行）
"""
import math
import random

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------- 复用 Transformer 组件 ----------
def scaled_dot_product_attention(Q, K, V, mask=None):
    d_k = Q.size(-1)
    scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(d_k)
    if mask is not None:
        scores = scores.masked_fill(mask == 0, float("-inf"))
    attn = F.softmax(scores, dim=-1)
    return torch.matmul(attn, V), attn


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

    def forward(self, x, mask=None):
        B, N, D = x.shape
        Q = self.W_q(x).view(B, N, self.num_heads, self.d_k).transpose(1, 2)
        K = self.W_k(x).view(B, N, self.num_heads, self.d_k).transpose(1, 2)
        V = self.W_v(x).view(B, N, self.num_heads, self.d_k).transpose(1, 2)
        out, attn = scaled_dot_product_attention(Q, K, V, mask)
        out = out.transpose(1, 2).contiguous().view(B, N, D)
        return self.W_o(out), attn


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
        B, N, D = x.shape
        h = self.norm1(x)
        Qh = self.attn.W_q(h).view(B, N, self.attn.num_heads, self.attn.d_k).transpose(1, 2)
        Kh = self.attn.W_k(h).view(B, N, self.attn.num_heads, self.attn.d_k).transpose(1, 2)
        Vh = self.attn.W_v(h).view(B, N, self.attn.num_heads, self.attn.d_k).transpose(1, 2)
        attn_out, _ = scaled_dot_product_attention(Qh, Kh, Vh, mask)
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, N, D)
        x = x + self.drop(self.attn.W_o(attn_out))
        x = x + self.drop(self.ff(self.norm2(x)))
        return x


# ---------- Mini GPT ----------
class MiniGPT(nn.Module):
    def __init__(self, vocab_size, d_model, num_heads, d_ff, num_layers, max_len):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.blocks = nn.ModuleList(
            [DecoderBlock(d_model, num_heads, d_ff) for _ in range(num_layers)]
        )
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        # weight tying: 输出投影与 token embedding 共享权重
        self.head.weight = self.tok_emb.weight

    def forward(self, idx):
        B, N = idx.shape
        pos = torch.arange(N, device=idx.device).unsqueeze(0)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        mask = torch.tril(torch.ones(N, N, device=idx.device))
        for blk in self.blocks:
            x = blk(x, mask)
        return self.head(self.norm(x))


# ---------- 解码策略 ----------
@torch.no_grad()
def greedy_decode(model, idx, max_new_tokens):
    """贪心解码：每步选概率最高的 token。"""
    model.eval()
    for _ in range(max_new_tokens):
        logits = model(idx)[:, -1, :]
        next_tok = logits.argmax(dim=-1, keepdim=True)
        idx = torch.cat([idx, next_tok], dim=1)
    return idx


@torch.no_grad()
def temperature_sample_decode(model, idx, max_new_tokens, temperature=1.0):
    """温度采样解码。"""
    model.eval()
    for _ in range(max_new_tokens):
        logits = model(idx)[:, -1, :] / max(temperature, 1e-8)
        probs = F.softmax(logits, dim=-1)
        next_tok = torch.multinomial(probs, num_samples=1)
        idx = torch.cat([idx, next_tok], dim=1)
    return idx


@torch.no_grad()
def top_k_sample_decode(model, idx, max_new_tokens, k=3):
    """Top-k 采样解码。"""
    model.eval()
    for _ in range(max_new_tokens):
        logits = model(idx)[:, -1, :]
        vals, ids = logits.topk(k, dim=-1)
        probs = F.softmax(vals, dim=-1)
        sampled = torch.multinomial(probs, num_samples=1)
        next_tok = ids.gather(-1, sampled)
        idx = torch.cat([idx, next_tok], dim=1)
    return idx


def main():
    random.seed(0)
    torch.manual_seed(0)

    print("=" * 60)
    print("1. 合成语料与小 GPT 训练")
    # 合成语料：模板化的句子，让模型学会模式
    templates = [
        ["BOS", "i", "love", "cats", "EOS"],
        ["BOS", "i", "love", "dogs", "EOS"],
        ["BOS", "i", "love", "birds", "EOS"],
        ["BOS", "i", "hate", "rain", "EOS"],
        ["BOS", "i", "hate", "snow", "EOS"],
        ["BOS", "i", "like", "music", "EOS"],
        ["BOS", "i", "like", "books", "EOS"],
    ]
    sentences = templates * 30

    vocab = sorted(set(w for s in sentences for w in s))
    word2id = {w: i for i, w in enumerate(vocab)}
    id2word = {i: w for w, i in word2id.items()}
    vocab_size = len(vocab)
    print(f"  词表: {vocab}")
    print(f"  词表大小: {vocab_size}")

    # 转为 id 序列
    data = [torch.tensor([word2id[w] for w in s]) for s in sentences]

    model = MiniGPT(
        vocab_size=vocab_size,
        d_model=32,
        num_heads=4,
        d_ff=64,
        num_layers=2,
        max_len=20,
    )
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)

    for epoch in range(100):
        random.shuffle(data)
        total_loss = 0.0
        for seq in data:
            x = seq[:-1].unsqueeze(0)  # 输入：除最后一个
            y = seq[1:].unsqueeze(0)   # 目标：除第一个（右移一位）
            logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, vocab_size), y.reshape(-1))
            opt.zero_grad()
            loss.backward()
            opt.step()
            total_loss += loss.item()
        if epoch % 20 == 0 or epoch == 99:
            print(f"  epoch {epoch:3d}  loss={total_loss/len(data):.4f}")

    def ids_to_words(ids):
        return [id2word[i.item()] for i in ids]

    print("=" * 60)
    print("2. 贪心解码生成")
    bos_id = word2id["BOS"]
    for prompt_word in ["i", "love", "i", "hate"]:
        # 给定 BOS + 第一个词，让模型续写
        start = torch.tensor([[bos_id, word2id[prompt_word]]])
        out = greedy_decode(model, start, max_new_tokens=3)
        print(f"  贪心 [{prompt_word} ...] -> {ids_to_words(out[0])}")

    print("=" * 60)
    print("3. 温度采样对比（多次采样看多样性）")
    start = torch.tensor([[bos_id, word2id["i"]]])
    for temp in [0.3, 1.0, 2.0]:
        outs = []
        for _ in range(3):
            out = temperature_sample_decode(
                model, start.clone(), max_new_tokens=3, temperature=temp
            )
            outs.append(" ".join(ids_to_words(out[0])))
        print(f"  T={temp}: {outs}")

    print("=" * 60)
    print("4. Top-k 采样（k=2）")
    start = torch.tensor([[bos_id, word2id["i"]]])
    for _ in range(3):
        out = top_k_sample_decode(model, start.clone(), max_new_tokens=3, k=2)
        print(f"  {ids_to_words(out[0])}")

    print("=" * 60)
    print("演示完成 ✓  小 GPT 学会生成模板化句子")


if __name__ == "__main__":
    main()
