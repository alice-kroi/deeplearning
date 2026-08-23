import torch
import torch.nn.functional as F
from typing import List, Tuple


def l2_search(query: torch.Tensor, docs: torch.Tensor, top_k: int = 5) -> Tuple[torch.Tensor, torch.Tensor]:
    distances = torch.cdist(query, docs, p=2)
    vals, idx = distances.topk(min(top_k, docs.shape[0]), largest=False)
    return vals, idx


def cosine_search(query: torch.Tensor, docs: torch.Tensor, top_k: int = 5) -> Tuple[torch.Tensor, torch.Tensor]:
    q_norm = F.normalize(query, p=2, dim=-1)
    d_norm = F.normalize(docs, p=2, dim=-1)
    scores = torch.matmul(q_norm, d_norm.t())
    vals, idx = scores.topk(min(top_k, docs.shape[0]), dim=-1)
    return vals, idx


def run_vector_search():
    print("=" * 60)
    print("向量搜索演示")
    print("=" * 60)
    torch.manual_seed(42)
    docs = torch.randn(10, 64)
    query = torch.randn(1, 64)
    top_k = 3
    cos_vals, cos_idx = cosine_search(query, docs, top_k)
    l2_vals, l2_idx = l2_search(query, docs, top_k)
    print(f"Cosine 搜索 top-{top_k}: 索引={cos_idx[0].tolist()}, 分数={cos_vals[0].tolist()}")
    print(f"L2 搜索 top-{top_k}: 索引={l2_idx[0].tolist()}, 距离={l2_vals[0].tolist()}")
    print("\n向量搜索: 基于语义相似度检索文档")


if __name__ == "__main__":
    run_vector_search()