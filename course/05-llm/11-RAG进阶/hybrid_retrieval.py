import torch
from typing import List, Dict


def reciprocal_rank_fusion(rankings: List[List[Dict]], k: int = 60) -> List[Dict]:
    scores = {}
    for ranking in rankings:
        for i, item in enumerate(ranking):
            doc_id = item.get("doc_id", i)
            scores[doc_id] = scores.get(doc_id, 0) + 1.0 / (k + i + 1)
    sorted_docs = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return [{"doc_id": d, "score": s} for d, s in sorted_docs]


def run_hybrid_retrieval():
    print("=" * 60)
    print("混合检索 + RRF 演示")
    print("=" * 60)
    dense_ranks = [{"doc_id": 0, "score": 0.9}, {"doc_id": 2, "score": 0.8}, {"doc_id": 1, "score": 0.7}]
    sparse_ranks = [{"doc_id": 1, "score": 0.85}, {"doc_id": 0, "score": 0.75}, {"doc_id": 3, "score": 0.65}]
    fused = reciprocal_rank_fusion([dense_ranks, sparse_ranks])
    for r in fused:
        print(f"  Doc {r['doc_id']}: RRF score={r['score']:.4f}")
    print("\n混合检索: 稠密+稀疏，RRF 融合排序")


if __name__ == "__main__":
    run_hybrid_retrieval()