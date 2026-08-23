import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class SmallGPT(nn.Module):
    def __init__(self, vocab_size: int = 500, d_model: int = 64, num_heads: int = 2,
                 num_layers: int = 2, max_seq: int = 32):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_enc = nn.Parameter(torch.randn(1, max_seq, d_model))
        layer = nn.TransformerDecoderLayer(d_model, num_heads, dim_feedforward=256, batch_first=True)
        self.transformer = nn.TransformerDecoder(layer, num_layers)
        self.output = nn.Linear(d_model, vocab_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.shape[1]
        emb = self.embedding(x) + self.pos_enc[:, :seq_len, :]
        mask = nn.Transformer.generate_square_subsequent_mask(seq_len, device=x.device)
        decoded = self.transformer(emb, emb, tgt_mask=mask)
        return self.output(decoded)


def sft_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()
    return F.cross_entropy(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))


def run_sft_demo():
    print("=" * 60)
    print("SFT 监督微调演示")
    print("=" * 60)

    torch.manual_seed(42)
    model = SmallGPT()
    x = torch.randint(0, 500, (4, 16))
    logits = model(x)
    loss = sft_loss(logits, x)
    print(f"SFT Loss: {loss.item():.4f}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    print("\n训练 3 步...")
    for step in range(3):
        logits = model(x)
        loss = sft_loss(logits, x)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        print(f"  Step {step}: loss={loss.item():.4f}")

    print("\nSFT: 用标注数据训练模型对齐指令遵循")


if __name__ == "__main__":
    run_sft_demo()