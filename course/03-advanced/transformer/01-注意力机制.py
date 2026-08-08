"""注意力机制演示：缩放点积注意力、多头注意力、位置编码、因果掩码。
运行：python 01-注意力机制.py
依赖：torch（CPU 即可，秒级运行）
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------- 1. 缩放点积注意力 ----------
def scaled_dot_product_attention(Q, K, V, mask=None):
    """Q: (..., n, d_k), K: (..., m, d_k), V: (..., m, d_v)
    返回: (out, attn)  out: (..., n, d_v)  attn: (..., n, m)
    """
    d_k = Q.size(-1)
    # QK^T / sqrt(d_k)
    scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(d_k)
    if mask is not None:
        # mask 中为 0 的位置将被屏蔽为 -inf，softmax 后变 0
        scores = scores.masked_fill(mask == 0, float("-inf"))
    attn = F.softmax(scores, dim=-1)
    out = torch.matmul(attn, V)
    return out, attn


# ---------- 2. 多头注意力 ----------
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        assert d_model % num_heads == 0, "d_model 必须能被 num_heads 整除"
        self.d_k = d_model // num_heads
        self.num_heads = num_heads
        # Q/K/V/O 投影
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)

    def forward(self, x, mask=None):
        B, N, D = x.shape
        # 投影后拆分多头: (B, N, D) -> (B, N, h, d_k) -> (B, h, N, d_k)
        Q = self.W_q(x).view(B, N, self.num_heads, self.d_k).transpose(1, 2)
        K = self.W_k(x).view(B, N, self.num_heads, self.d_k).transpose(1, 2)
        V = self.W_v(x).view(B, N, self.num_heads, self.d_k).transpose(1, 2)
        out, attn = scaled_dot_product_attention(Q, K, V, mask)
        # 合并多头: (B, h, N, d_k) -> (B, N, D)
        out = out.transpose(1, 2).contiguous().view(B, N, D)
        return self.W_o(out), attn


# ---------- 3. 正弦/余弦位置编码 ----------
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=1000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1).float()
        # 10000^(2i/d) 的倒数
        div = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        # (1, max_len, d_model) 作为 buffer
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        # x: (B, N, D)
        return x + self.pe[:, : x.size(1)]


# ---------- 4. 因果掩码 ----------
def make_causal_mask(n):
    """返回 (n, n) 下三角为 1，上三角为 0 的 mask。"""
    return torch.tril(torch.ones(n, n))


def main():
    torch.manual_seed(42)
    print("=" * 60)
    print("1. 缩放点积注意力（无学习参数，纯函数）")
    n, d_k, d_v = 4, 8, 8
    Q = torch.randn(n, d_k)
    K = torch.randn(n, d_k)
    V = torch.randn(n, d_v)
    out, attn = scaled_dot_product_attention(Q, K, V)
    print(f"  Q/K/V shape: {tuple(Q.shape)}")
    print(f"  out shape: {tuple(out.shape)}")
    print(f"  attn shape: {tuple(attn.shape)}")
    print(f"  attn 每行和（应为 1）: {attn.sum(dim=-1).tolist()}")

    print("=" * 60)
    print("2. 因果掩码（解码器用）")
    mask = make_causal_mask(n)
    out_m, attn_m = scaled_dot_product_attention(Q, K, V, mask=mask)
    print("  mask:")
    print(mask.int().numpy())
    print("  带掩码的注意力矩阵（上三角应为 0）:")
    print(attn_m.numpy().round(3))

    print("=" * 60)
    print("3. 多头注意力")
    d_model, num_heads = 16, 4
    mha = MultiHeadAttention(d_model, num_heads)
    x = torch.randn(2, 6, d_model)  # batch=2, seq=6
    y, attn = mha(x)
    print(f"  输入 shape: {tuple(x.shape)}")
    print(f"  输出 shape: {tuple(y.shape)} （应与输入一致）")
    print(f"  注意力 shape: {tuple(attn.shape)}")
    # 检查每头每行和为 1
    print(f"  注意力每行和（应为 1）: {attn.sum(dim=-1).mean().item():.4f}")

    print("=" * 60)
    print("4. 位置编码")
    pe = PositionalEncoding(d_model=16, max_len=20)
    x = torch.zeros(1, 5, 16)
    y = pe(x)
    # 第 0 个位置的偶数维应为 sin(0)=0，奇数维应为 cos(0)=1
    print(f"  pos0 前 4 维: {y[0, 0, :4].tolist()}")
    print(f"  pos1 前 4 维: {y[0, 1, :4].tolist()}")
    print("  （pos0 偶数维=0, 奇数维=1；pos1 开始变化）")

    print("=" * 60)
    print("5. 小训练：让多头注意力学会'复制'输入")
    # 目标：输出 = 输入（自监督，验证梯度能流通）
    mha = MultiHeadAttention(d_model=8, num_heads=2)
    opt = torch.optim.Adam(mha.parameters(), lr=0.01)
    x = torch.randn(4, 5, 8)
    target = x.clone()  # 学会近似恒等映射
    for step in range(50):
        out, _ = mha(x)
        loss = ((out - target) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 10 == 0 or step == 49:
            print(f"  step {step:3d}  loss = {loss.item():.4f}")
    print("  （loss 应明显下降，说明前向/反向都正确）")

    print("=" * 60)
    print("全部演示完成 ✓")


if __name__ == "__main__":
    main()
