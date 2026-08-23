import torch
import torch.nn as nn


class MedusaHead(nn.Module):
    def __init__(self, d_model: int, vocab_size: int, num_heads: int = 4):
        super().__init__()
        self.num_heads = num_heads
        self.heads = nn.ModuleList([
            nn.Linear(d_model, vocab_size) for _ in range(num_heads)
        ])

    def forward(self, x: torch.Tensor):
        return torch.stack([head(x) for head in self.heads], dim=1)


def run_medusa():
    print("=" * 60)
    print("Medusa 多头投机解码演示")
    print("=" * 60)

    torch.manual_seed(42)
    head = MedusaHead(64, 100, num_heads=4)
    x = torch.randn(2, 8, 64)
    out = head(x)
    print(f"输入: {x.shape}")
    print(f"输出: {out.shape}")
    print(f"Medusa Heads: 并行预测多个未来 token")
    print("\nMedusa: 单模型多头发散，无需独立草稿模型")


if __name__ == "__main__":
    run_medusa()