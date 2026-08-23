import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional


class SimpleTransformer(nn.Module):
    def __init__(self, vocab_size: int = 1000, d_model: int = 128, num_heads: int = 4,
                 num_layers: int = 2, d_ff: int = 512, max_seq_len: int = 64):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoding = nn.Parameter(torch.randn(1, max_seq_len, d_model))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=num_heads, dim_feedforward=d_ff,
            batch_first=True, dropout=0.1,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.output_proj = nn.Linear(d_model, vocab_size)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        seq_len = x.shape[1]
        emb = self.embedding(x) + self.pos_encoding[:, :seq_len, :]
        if mask is None:
            mask = nn.Transformer.generate_square_subsequent_mask(seq_len, device=x.device)
        encoded = self.transformer(emb, mask=mask, is_causal=True)
        logits = self.output_proj(encoded)
        return logits


def clm_loss(logits: torch.Tensor, labels: torch.Tensor, ignore_index: int = -100) -> torch.Tensor:
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()
    loss = F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
        ignore_index=ignore_index,
    )
    return loss


def compute_ppl(loss: torch.Tensor) -> float:
    return torch.exp(loss).item()


def run_clm_loss_demo():
    print("=" * 60)
    print("CLM 损失函数演示")
    print("=" * 60)

    torch.manual_seed(42)
    model = SimpleTransformer(vocab_size=500, d_model=64, num_heads=2, num_layers=1)

    input_ids = torch.randint(0, 500, (4, 16))
    logits = model(input_ids)

    loss = clm_loss(logits, input_ids)
    ppl = compute_ppl(loss)

    print(f"输入形状: {input_ids.shape}")
    print(f"Logits 形状: {logits.shape}")
    print(f"CLM 损失: {loss.item():.4f}")
    print(f"困惑度 PPL: {ppl:.2f}")

    print("\nCLM 损失要点：")
    print("  1. Shift: 位置 t 的 logits 预测位置 t+1 的 token")
    print("  2. 交叉熵: 负对数似然")
    print("  3. PPL = exp(loss): 几何平均概率的倒数")
    print("  4. ignore_index 处理 padding 位置")


if __name__ == "__main__":
    run_clm_loss_demo()