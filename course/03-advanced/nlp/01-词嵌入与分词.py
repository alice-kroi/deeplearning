"""词嵌入与分词演示：BPE 简化实现 + Word2Vec Skip-gram 训练。
运行：python 01-词嵌入与分词.py
依赖：torch（CPU 即可，秒级运行）
"""
import random
from collections import Counter

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------- 1. 简化版 BPE ----------
def merge_pair(word, pair, new_token):
    """在 word（token 列表）中把所有出现的 pair 合并为 new_token。"""
    merged = []
    i = 0
    while i < len(word):
        if i < len(word) - 1 and (word[i], word[i + 1]) == pair:
            merged.append(new_token)
            i += 2
        else:
            merged.append(word[i])
            i += 1
    return merged


def bpe_train(words, num_merges=20):
    """words: list of list of chars。返回 merges 列表。"""
    corpus = [list(w) for w in words]
    merges = []
    for step in range(num_merges):
        pairs = Counter()
        for word in corpus:
            for i in range(len(word) - 1):
                pairs[(word[i], word[i + 1])] += 1
        if not pairs:
            break
        best = pairs.most_common(1)[0][0]
        new_token = best[0] + best[1]
        merges.append(best)
        corpus = [merge_pair(w, best, new_token) for w in corpus]
    return merges, corpus


# ---------- 2. Skip-gram 模型 ----------
class SkipGram(nn.Module):
    def __init__(self, vocab_size, embed_dim):
        super().__init__()
        self.center_emb = nn.Embedding(vocab_size, embed_dim)
        self.context_emb = nn.Embedding(vocab_size, embed_dim)
        # 初始化
        nn.init.uniform_(self.center_emb.weight, -0.1, 0.1)
        nn.init.uniform_(self.context_emb.weight, -0.1, 0.1)

    def forward(self, center, context):
        v = self.center_emb(center)  # (B, D)
        u = self.context_emb(context)  # (B, D)
        return (v * u).sum(dim=-1)  # (B,)


def neg_sampling_loss(score_pos, score_neg):
    """正样本应 sigmoid 后接近 1，负样本接近 0。"""
    loss_pos = -F.logsigmoid(score_pos).mean()
    loss_neg = -F.logsigmoid(-score_neg).mean()
    return loss_pos + loss_neg


# ---------- 3. 生成训练样本 ----------
def build_skipgram_data(token_ids, window=2):
    """从 token id 序列生成 (center, context) 对。"""
    pairs = []
    for i in range(len(token_ids)):
        for j in range(max(0, i - window), min(len(token_ids), i + window + 1)):
            if i != j:
                pairs.append((token_ids[i], token_ids[j]))
    return pairs


def main():
    random.seed(0)
    torch.manual_seed(0)

    print("=" * 60)
    print("1. BPE 简化演示")
    words = ["low", "lower", "newest", "widest", "new", "wide"]
    merges, corpus = bpe_train(words, num_merges=10)
    print(f"  原始词: {words}")
    print(f"  合并规则（前 {len(merges)} 条）:")
    for i, (a, b) in enumerate(merges):
        print(f"    {i+1}. ('{a}', '{b}') -> '{a+b}'")
    print(f"  分词结果: {[' '.join(w) for w in corpus]}")

    print("=" * 60)
    print("2. Skip-gram 训练")
    # 合成语料：重复的句子，让模型学到词共现
    sentences = [
        ["the", "cat", "sat", "on", "the", "mat"],
        ["the", "dog", "sat", "on", "the", "rug"],
        ["the", "cat", "lay", "on", "the", "rug"],
        ["the", "dog", "lay", "on", "the", "mat"],
    ] * 20

    # 构建词表
    vocab = sorted(set(w for s in sentences for w in s))
    word2id = {w: i for i, w in enumerate(vocab)}
    id2word = {i: w for w, i in word2id.items()}
    vocab_size = len(vocab)
    print(f"  词表大小: {vocab_size}  词表: {vocab}")

    # 生成训练样本
    pairs = []
    for s in sentences:
        ids = [word2id[w] for w in s]
        pairs.extend(build_skipgram_data(ids, window=2))
    print(f"  训练样本数: {len(pairs)}")

    embed_dim = 16
    model = SkipGram(vocab_size, embed_dim)
    opt = torch.optim.Adam(model.parameters(), lr=0.01)

    # 负采样：从均匀分布采样（小词表足够）
    num_neg = 4
    for epoch in range(100):
        random.shuffle(pairs)
        total_loss = 0.0
        n_batch = 0
        batch_size = 32
        for i in range(0, len(pairs), batch_size):
            batch = pairs[i : i + batch_size]
            center = torch.tensor([p[0] for p in batch])
            context = torch.tensor([p[1] for p in batch])
            neg = torch.randint(0, vocab_size, (len(batch), num_neg))

            score_pos = model(center, context)  # (B,)
            # 负样本：(B, K)
            v = model.center_emb(center)  # (B, D)
            u_neg = model.context_emb(neg)  # (B, K, D)
            score_neg = (v.unsqueeze(1) * u_neg).sum(dim=-1)  # (B, K)

            loss = neg_sampling_loss(score_pos, score_neg)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total_loss += loss.item()
            n_batch += 1
        if epoch % 20 == 0 or epoch == 99:
            print(f"  epoch {epoch:3d}  loss={total_loss/n_batch:.4f}")

    print("=" * 60)
    print("3. 词向量相似度查询")
    embeddings = model.center_emb.weight.detach()
    def find_similar(word, topk=3):
        if word not in word2id:
            return []
        wid = word2id[word]
        vec = embeddings[wid]
        sims = F.cosine_similarity(vec.unsqueeze(0), embeddings)
        sims[wid] = -1  # 排除自己
        top = sims.topk(topk)
        return [(id2word[i.item()], sims[i].item()) for i in top.indices]

    for w in ["cat", "dog", "mat", "rug", "the"]:
        sims = find_similar(w, topk=3)
        print(f"  '{w}' 最相似: {sims}")

    print("=" * 60)
    print("4. 词类比实验：cat - sat + lay ≈ ?")
    # 期望：cat 与 dog 都作主语，sat 与 lay 都作动词
    def analogy(a, b, c):
        if a in word2id and b in word2id and c in word2id:
            va = embeddings[word2id[a]]
            vb = embeddings[word2id[b]]
            vc = embeddings[word2id[c]]
            target = vb - va + vc
            sims = F.cosine_similarity(target.unsqueeze(0), embeddings)
            top = sims.topk(1)
            return id2word[top.indices[0].item()], top.values[0].item()
        return None

    result = analogy("cat", "sat", "lay")
    print(f"  cat - sat + lay ≈ {result}")

    print("=" * 60)
    print("演示完成 ✓  BPE 分词与 Skip-gram 词向量训练成功")


if __name__ == "__main__":
    main()
