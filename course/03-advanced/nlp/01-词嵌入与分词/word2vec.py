import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from collections import Counter
import math


class SkipGram(nn.Module):
    def __init__(self, vocab_size, embed_dim):
        super().__init__()
        self.center_emb = nn.Embedding(vocab_size, embed_dim)
        self.context_emb = nn.Embedding(vocab_size, embed_dim)

    def forward(self, center, context):
        v = self.center_emb(center)
        u = self.context_emb(context)
        score = (v * u).sum(dim=-1)
        return score


def neg_sampling_loss(score_pos, score_neg):
    loss_pos = -F.logsigmoid(score_pos).mean()
    loss_neg = -F.logsigmoid(-score_neg).mean()
    return loss_pos + loss_neg


def build_training_pairs(sentences, window_size=2):
    pairs = []
    for sent in sentences:
        tokens = sent
        for i, center in enumerate(tokens):
            for j in range(max(0, i - window_size), min(len(tokens), i + window_size + 1)):
                if j != i:
                    pairs.append((center, tokens[j]))
    return pairs


def train_word2vec():
    print("=== Skip-gram Word2Vec 训练演示 ===")
    vocab = {
        "the": 0, "cat": 1, "sat": 2, "on": 3, "mat": 4,
        "dog": 5, "ran": 6, "in": 7, "park": 8, "bird": 9,
        "flew": 10, "over": 11, "tree": 12, "fish": 13,
        "swam": 14, "river": 15, "happy": 16, "sad": 17,
    }
    itoc = {v: k for k, v in vocab.items()}
    sentences = [
        ["the", "cat", "sat", "on", "the", "mat"],
        ["the", "dog", "ran", "in", "the", "park"],
        ["a", "bird", "flew", "over", "the", "tree"],
        ["a", "fish", "swam", "in", "the", "river"],
        ["the", "cat", "was", "happy"],
        ["the", "dog", "was", "sad"],
    ]
    tokenized = [[vocab[w] for w in sent if w in vocab] for sent in sentences]
    pairs = build_training_pairs(tokenized, window_size=2)
    print(f"词表大小: {len(vocab)}")
    print(f"训练对数: {len(pairs)}")

    embed_dim = 32
    model = SkipGram(len(vocab), embed_dim)
    optimizer = optim.SGD(model.parameters(), lr=0.05)

    word_freq = Counter()
    for sent in tokenized:
        word_freq.update(sent)
    noise_table = []
    for word, freq in word_freq.items():
        noise_table.extend([word] * int(freq ** 0.75 * 100))

    epochs = 50
    batch_size = 16
    for epoch in range(epochs):
        total_loss = 0.0
        perm = torch.randperm(len(pairs))
        for i in range(0, len(pairs), batch_size):
            idx = perm[i:i + batch_size]
            batch_pairs = [pairs[j] for j in idx]
            centers = torch.tensor([p[0] for p in batch_pairs])
            contexts = torch.tensor([p[1] for p in batch_pairs])
            neg_samples = torch.randint(0, len(noise_table), (len(batch_pairs), 5))
            neg_contexts = torch.tensor([[noise_table[n] for n in ns] for ns in neg_samples])

            score_pos = model(centers, contexts)
            score_neg = model(centers.unsqueeze(1).expand(-1, 5), neg_contexts)
            loss = neg_sampling_loss(score_pos, score_neg)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        if (epoch + 1) % 20 == 0:
            print(f"  Epoch {epoch + 1}, Loss: {total_loss / (len(pairs) // batch_size):.4f}")

    print("\n词向量相似度演示:")
    center_vecs = model.center_emb.weight.data
    for word in ["cat", "dog", "bird"]:
        if word in vocab:
            idx = vocab[word]
            vec = center_vecs[idx]
            sims = F.cosine_similarity(vec.unsqueeze(0), center_vecs, dim=1)
            top3 = sims.topk(4)
            similar_words = [(itoc[i], f"{s:.3f}") for i, s in zip(top3.indices.tolist(), top3.values.tolist())]
            print(f"  '{word}' 最相似的词: {similar_words}")


if __name__ == "__main__":
    train_word2vec()