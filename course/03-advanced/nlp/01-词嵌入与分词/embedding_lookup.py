import torch
import torch.nn as nn


class EmbeddingLookup(nn.Module):
    def __init__(self, vocab_size, embed_dim):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, embed_dim)

    def forward(self, token_ids):
        return self.emb(token_ids)

    def get_vector(self, token_id):
        return self.emb.weight[token_id].detach()

    def cosine_similarity(self, id1, id2):
        v1 = self.get_vector(id1)
        v2 = self.get_vector(id2)
        return torch.dot(v1, v2) / (v1.norm() * v2.norm() + 1e-8)


def demo_embedding_lookup():
    print("=== Embedding Lookup 演示 ===")
    vocab_size, embed_dim = 10, 8
    emb = EmbeddingLookup(vocab_size, embed_dim)
    ids = torch.tensor([0, 3, 7])
    vectors = emb(ids)
    print(f"词表大小: {vocab_size}, 嵌入维度: {embed_dim}")
    print(f"输入 token IDs: {ids.tolist()}")
    print(f"嵌入向量形状: {vectors.shape}")
    print(f"向量示例: {vectors[0].tolist()}")

    print("\n=== 语义相似度 ===")
    for i in range(min(5, vocab_size)):
        for j in range(i + 1, min(5, vocab_size)):
            sim = emb.cosine_similarity(i, j).item()
            print(f"  token {i} vs token {j}: 相似度 = {sim:.4f}")

    print("\n=== 类比推理 ===")
    embeddings = emb.emb.weight.data
    if embeddings.size(0) >= 4:
        result = embeddings[1] - embeddings[2] + embeddings[3]
        sims = F.cosine_similarity(result.unsqueeze(0), embeddings, dim=1)
        top_idx = sims.topk(3).indices.tolist()
        print(f"  vec(1) - vec(2) + vec(3) 最接近: tokens {top_idx}, 相似度: {sims[top_idx].tolist()}")


if __name__ == "__main__":
    demo_embedding_lookup()


import torch.nn.functional as F

if __name__ == "__main__":
    pass