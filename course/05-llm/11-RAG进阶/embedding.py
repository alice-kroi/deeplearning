import torch
import torch.nn as nn


class ToyEmbedding(nn.Module):
    def __init__(self, vocab_size: int = 1000, embed_dim: int = 64):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.projection = nn.Linear(embed_dim, embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        emb = self.embedding(x)
        return self.projection(emb.mean(dim=1))

    def encode(self, text: str) -> torch.Tensor:
        tokens = torch.tensor([ord(c) % 1000 for c in text])
        if tokens.numel() < 1:
            tokens = torch.zeros(1, dtype=torch.long)
        with torch.no_grad():
            return self.forward(tokens.unsqueeze(0))


def run_embedding():
    print("=" * 60)
    print("Embedding 模型演示")
    print("=" * 60)
    torch.manual_seed(42)
    model = ToyEmbedding()
    texts = ["你好世界", "深度学习", "机器学习"]
    embs = [model.encode(t) for t in texts]
    for t, e in zip(texts, embs):
        print(f"  '{t}': shape={e.shape}, norm={e.norm().item():.4f}")
    print("\nEmbedding: 将文本映射到高维向量空间")


if __name__ == "__main__":
    run_embedding()