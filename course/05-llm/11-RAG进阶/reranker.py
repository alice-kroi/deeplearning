import torch
import torch.nn as nn


class CrossEncoderReranker(nn.Module):
    def __init__(self, d_model: int = 64):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(d_model * 2, d_model), nn.ReLU(), nn.Linear(d_model, 1)
        )

    def forward(self, query_emb: torch.Tensor, doc_emb: torch.Tensor) -> torch.Tensor:
        combined = torch.cat([query_emb, doc_emb], dim=-1)
        return self.encoder(combined).squeeze(-1)


def run_reranker():
    print("=" * 60)
    print("重排序器演示")
    print("=" * 60)
    torch.manual_seed(42)
    reranker = CrossEncoderReranker()
    q = torch.randn(1, 64)
    docs = torch.randn(5, 64)
    scores = reranker(q.expand(5, -1), docs)
    ranked = torch.argsort(scores, descending=True)
    print(f"文档排序: {ranked.tolist()}")
    print(f"分数: {scores.tolist()}")
    print("\n重排序: Cross-encoder 精排，提升检索精度")


if __name__ == "__main__":
    run_reranker()