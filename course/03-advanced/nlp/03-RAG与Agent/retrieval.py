import torch
import torch.nn.functional as F


def retrieve(query_emb, doc_embs, topk=2):
    sims = F.cosine_similarity(query_emb, doc_embs)
    vals, idx = sims.topk(topk)
    return idx.tolist(), sims.tolist()


if __name__ == "__main__":
    print("=== 向量检索演示 ===")
    q_emb = torch.randn(1, 16)
    q_emb = F.normalize(q_emb, dim=-1)
    doc_embs = torch.randn(5, 16)
    doc_embs = F.normalize(doc_embs, dim=-1)
    idx, sims = retrieve(q_emb, doc_embs, topk=3)
    print(f"查询向量: {q_emb[0, :4].tolist()}...")
    print(f"Top-3 文档索引: {idx}")
    print(f"相似度分数: {[f'{s:.4f}' for s in sims]}")