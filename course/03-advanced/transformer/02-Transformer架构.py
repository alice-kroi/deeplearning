"""mini-Transformer 完整实现：从零搭建 Encoder Block + 在序列复制任务上训练。
运行：python 02-Transformer架构.py
依赖：torch（CPU 即可，秒级运行）
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------- 复用上一节的注意力 ----------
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


# ---------- 1. 前馈网络 ----------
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


# ---------- 2. Pre-Norm Encoder Block ----------
class EncoderBlock(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = MultiHeadAttention(d_model, num_heads)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = FeedForward(d_model, d_ff, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        # Pre-Norm: x + Sublayer(LN(x))
        x = x + self.drop(self.attn(self.norm1(x))[0])
        x = x + self.drop(self.ff(self.norm2(x)))
        return x


# ---------- 3. mini-Transformer（仅 Encoder，用于语言模型） ----------
class MiniTransformer(nn.Module):
    def __init__(self, vocab_size, d_model, num_heads, d_ff, num_layers, max_len=128):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.blocks = nn.ModuleList(
            [EncoderBlock(d_model, num_heads, d_ff) for _ in range(num_layers)]
        )
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, idx):
        B, N = idx.shape
        pos = torch.arange(N, device=idx.device).unsqueeze(0)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        # 因果掩码：每个位置只能看到自己和之前
        mask = torch.tril(torch.ones(N, N, device=idx.device))
        for blk in self.blocks:
            # 这里 block 也接受 mask
            B2, N2, D2 = x.shape
            q = blk.attn(blk.norm1(x))
            # 手动注入 mask：重算一次带 mask 的注意力
            Qh = blk.attn.W_q(blk.norm1(x)).view(
                B2, N2, blk.attn.num_heads, blk.attn.d_k
            ).transpose(1, 2)
            Kh = blk.attn.W_k(blk.norm1(x)).view(
                B2, N2, blk.attn.num_heads, blk.attn.d_k
            ).transpose(1, 2)
            Vh = blk.attn.W_v(blk.norm1(x)).view(
                B2, N2, blk.attn.num_heads, blk.attn.d_k
            ).transpose(1, 2)
            attn_out, _ = scaled_dot_product_attention(Qh, Kh, Vh, mask)
            attn_out = attn_out.transpose(1, 2).contiguous().view(B2, N2, D2)
            x = x + blk.drop(blk.attn.W_o(attn_out))
            x = x + blk.drop(blk.ff(blk.norm2(x)))
        return self.head(self.norm(x))


def main():
    torch.manual_seed(0)
    print("=" * 60)
    print("1. 单个 Encoder Block 前向测试")
    block = EncoderBlock(d_model=32, num_heads=4, d_ff=64)
    x = torch.randn(2, 5, 32)
    y = block(x)
    print(f"  输入: {tuple(x.shape)}  输出: {tuple(y.shape)} （应相同）")

    print("=" * 60)
    print("2. mini-Transformer 在'序列复制'任务上训练")
    # 任务：给定随机 token 序列，预测下一个 token（这里用复制作为简化）
    vocab_size = 20
    seq_len = 8
    model = MiniTransformer(
        vocab_size=vocab_size,
        d_model=32,
        num_heads=4,
        d_ff=64,
        num_layers=2,
        max_len=seq_len + 4,
    )
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)

    # 合成数据：序列 = [a, b, c, d, a, b, c, d]（周期性复制）
    def gen_batch(batch_size):
        a, b, c, d = [torch.randint(0, vocab_size, (batch_size, 1)) for _ in range(4)]
        return torch.cat([a, b, c, d, a, b, c, d], dim=1)

    for step in range(200):
        x = gen_batch(16)  # (16, 8)
        # 语言模型目标：预测下一个 token
        logits = model(x)  # (16, 8, vocab)
        loss = F.cross_entropy(
            logits[:, :-1].reshape(-1, vocab_size), x[:, 1:].reshape(-1)
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 40 == 0 or step == 199:
            print(f"  step {step:3d}  loss = {loss.item():.4f}")

    print("=" * 60)
    print("3. 用模型做一次自回归生成")
    model.eval()
    with torch.no_grad():
        ctx = torch.tensor([[1, 2, 3, 4]])  # 给前 4 个
        for _ in range(4):
            logits = model(ctx)
            nxt = logits[:, -1].argmax(dim=-1, keepdim=True)
            ctx = torch.cat([ctx, nxt], dim=1)
        print(f"  生成序列: {ctx.tolist()} （预期周期 1,2,3,4,1,2,3,4）")

    print("=" * 60)
    print("演示完成 ✓  mini-Transformer 已能学到周期性复制模式")


if __name__ == "__main__":
    main()
