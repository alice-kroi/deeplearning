import torch
import torch.nn as nn
import torch.nn.functional as F


class SimpleVectorStore:
    def __init__(self):
        self.docs = []
        self.embs = None
        self.embedder = None

    def set_embedder(self, embedder):
        self.embedder = embedder

    def add_documents(self, documents):
        if self.embedder is None:
            raise ValueError("请先设置 embedder")
        self.docs = documents
        all_embs = []
        for doc in documents:
            token_ids = self._tokenize(doc)
            emb = self.embedder(token_ids)
            all_embs.append(emb)
        self.embs = torch.cat(all_embs, dim=0)
        print(f"已添加 {len(documents)} 个文档")

    def _tokenize(self, text, max_len=10):
        tokens = [min(ord(c) % 26 + 1, 26) for c in text[:max_len]]
        while len(tokens) < max_len:
            tokens.append(0)
        return torch.tensor([tokens], dtype=torch.long)

    def search(self, query, top_k=2):
        if self.embs is None or self.embedder is None:
            return []
        query_tokens = self._tokenize(query)
        q_emb = self.embedder(query_tokens)
        sims = F.cosine_similarity(q_emb, self.embs)
        vals, idx = sims.topk(min(top_k, len(self.docs)))
        results = [(self.docs[idx[i].item()], vals[i].item()) for i in range(len(vals))]
        return results


class TinyEmbedder(nn.Module):
    def __init__(self, vocab_size, embed_dim):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, embed_dim)
        self.proj = nn.Linear(embed_dim, embed_dim)

    def forward(self, token_ids):
        x = self.emb(token_ids).mean(dim=1)
        return self.proj(x)


if __name__ == "__main__":
    print("=== 向量存储演示 ===")
    embedder = TinyEmbedder(32, 16)
    store = SimpleVectorStore()
    store.set_embedder(embedder)
    store.add_documents([
        "GPT-4于2023年发布",
        "BERT于2018年发布",
        "GPT-3于2020年发布",
        "Transformer于2017年发布",
    ])
    results = store.search("GPT最新模型", top_k=2)
    print(f"\n查询: 'GPT最新模型'")
    for doc, score in results:
        print(f"  [{score:.3f}] {doc}")