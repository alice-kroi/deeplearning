import torch
import math


class RoPE(nn.Module):
    def __init__(self, dim: int, max_seq_len: int = 4096, base: float = 10000.0):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        t = torch.arange(max_seq_len).float()
        freqs = torch.einsum("i,j->ij", t, inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        self.register_buffer("cos_cached", emb.cos().unsqueeze(0))
        self.register_buffer("sin_cached", emb.sin().unsqueeze(0))

    def forward(self, x: torch.Tensor, seq_len: int = None):
        if seq_len is None:
            seq_len = x.shape[-2]
        cos = self.cos_cached[:, :seq_len, :]
        sin = self.sin_cached[:, :seq_len, :]
        x1, x2 = x.chunk(2, dim=-1)
        rotated = torch.cat([-x2, x1], dim=-1)
        return x * cos + rotated * sin


def run_rope():
    print("=" * 60)
    print("RoPE 旋转位置编码演示")
    print("=" * 60)
    rope = RoPE(64, max_seq_len=32)
    x = torch.randn(2, 4, 16, 64)
    out = rope(x, seq_len=16)
    print(f"输入: {x.shape}")
    print(f"输出: {out.shape}")
    print(f"RoPE: 旋转位置编码，支持长上下文泛化")


if __name__ == "__main__":
    run_rope()