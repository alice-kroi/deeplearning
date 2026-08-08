"""BERT 与 GPT 演示：在合成数据上演示 MLM 与自回归语言建模。
运行：python 03-BERT与GPT.py
依赖：torch（CPU 即可，秒级运行）
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------- 复用注意力与 FFN ----------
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


# ---------- 通用 Block（带可选 mask） ----------
class TransformerBlock(nn.Module):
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


# ---------- 1. GPT：Decoder-only，自回归 ----------
class MiniGPT(nn.Module):
    def __init__(self, vocab_size, d_model, num_heads, d_ff, num_layers, max_len):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.blocks = nn.ModuleList(
            [TransformerBlock(d_model, num_heads, d_ff) for _ in range(num_layers)]
        )
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, idx):
        B, N = idx.shape
        pos = torch.arange(N, device=idx.device).unsqueeze(0)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        mask = torch.tril(torch.ones(N, N, device=idx.device))  # 因果掩码
        for blk in self.blocks:
            x = blk(x, mask)
        return self.head(self.norm(x))


# ---------- 2. BERT：Encoder-only，双向 ----------
class MiniBERT(nn.Module):
    def __init__(self, vocab_size, d_model, num_heads, d_ff, num_layers, max_len):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.blocks = nn.ModuleList(
            [TransformerBlock(d_model, num_heads, d_ff) for _ in range(num_layers)]
        )
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, idx):
        B, N = idx.shape
        pos = torch.arange(N, device=idx.device).unsqueeze(0)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        for blk in self.blocks:
            x = blk(x, mask=None)  # 双向，无掩码
        return self.head(self.norm(x))


# ---------- 3. MLM 随机 mask ----------
def random_mask(tokens, mask_id, mask_prob=0.15):
    """返回 masked 输入与 mask 位置（布尔）。"""
    mask_flag = torch.rand_like(tokens.float()) < mask_prob
    masked = tokens.clone()
    masked[mask_flag] = mask_id
    return masked, mask_flag


def main():
    torch.manual_seed(0)
    vocab_size = 16
    mask_id = vocab_size  # 用 vocab_size 作为 [MASK] 的 id
    seq_len = 8
    d_model, num_heads, d_ff, num_layers = 32, 4, 64, 2

    print("=" * 60)
    print("1. GPT 自回归语言模型训练（合成数据）")
    gpt = MiniGPT(vocab_size, d_model, num_heads, d_ff, num_layers, max_len=seq_len)
    opt_g = torch.optim.Adam(gpt.parameters(), lr=3e-3)

    # 合成数据：周期性序列 [a,b,c,d,a,b,c,d]，a,b,c,d 随机
    def gen_batch(bs):
        head = torch.randint(0, vocab_size, (bs, 4))
        return torch.cat([head, head], dim=1)  # (bs, 8)

    for step in range(150):
        x = gen_batch(16)
        logits = gpt(x)
        # 因果 LM：预测下一个 token
        loss = F.cross_entropy(
            logits[:, :-1].reshape(-1, vocab_size), x[:, 1:].reshape(-1)
        )
        opt_g.zero_grad()
        loss.backward()
        opt_g.step()
        if step % 30 == 0 or step == 149:
            print(f"  step {step:3d}  loss = {loss.item():.4f}")

    # 自回归生成
    gpt.eval()
    with torch.no_grad():
        ctx = torch.tensor([[5, 6, 7, 8]])
        for _ in range(4):
            logits = gpt(ctx)
            nxt = logits[:, -1].argmax(dim=-1, keepdim=True)
            ctx = torch.cat([ctx, nxt], dim=1)
        print(f"  GPT 生成: {ctx.tolist()}  (期望 5,6,7,8,5,6,7,8)")

    print("=" * 60)
    print("2. BERT MLM 训练（合成数据）")
    bert = MiniBERT(
        vocab_size + 1,  # 多一个 [MASK] token
        d_model,
        num_heads,
        d_ff,
        num_layers,
        max_len=seq_len,
    )
    opt_b = torch.optim.Adam(bert.parameters(), lr=3e-3)

    for step in range(150):
        x = gen_batch(16)  # 原始 token（不含 mask）
        masked, mask_flag = random_mask(x, mask_id, mask_prob=0.3)
        logits = bert(masked)  # (16, 8, vocab+1)
        # 只在 mask 位置计算损失
        if mask_flag.sum() == 0:
            continue
        target = x[mask_flag]  # 原始 token
        pred = logits[mask_flag]  # 预测
        loss = F.cross_entropy(pred, target)
        opt_b.zero_grad()
        loss.backward()
        opt_b.step()
        if step % 30 == 0 or step == 149:
            print(f"  step {step:3d}  loss = {loss.item():.4f}")

    # 测试 MLM
    bert.eval()
    with torch.no_grad():
        test = torch.tensor([[2, 3, 4, 5, 2, 3, 4, 5]])
        masked, mask_flag = random_mask(test, mask_id, mask_prob=0.25)
        print(f"  原始:    {test.tolist()[0]}")
        print(f"  masked:  {masked.tolist()[0]}")
        logits = bert(masked)
        pred = logits.argmax(dim=-1)
        # 显示 mask 位置的预测
        for i in range(seq_len):
            if mask_flag[0, i]:
                print(f"    位置 {i}: 真值={test[0,i].item()}  预测={pred[0,i].item()}")

    print("=" * 60)
    print("演示完成 ✓  GPT 学会自回归生成，BERT 学会 MLM 预测")


if __name__ == "__main__":
    main()
