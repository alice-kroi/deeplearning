"""多模态模型演示：简化版 CLIP 双塔结构与图文对比学习。
运行：python 03-多模态模型.py
依赖：torch（CPU 即可，秒级运行）
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------- 1. 图像编码器 ----------
class SimpleImageEncoder(nn.Module):
    """简化图像编码器：CNN + 投影到统一空间。"""

    def __init__(self, out_dim):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 16, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 32, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),  # 自适应池化到 1x1
        )
        self.proj = nn.Linear(32, out_dim)

    def forward(self, x):
        x = self.cnn(x).flatten(1)  # (B, 32)
        return self.proj(x)  # (B, out_dim)


# ---------- 2. 文本编码器 ----------
class SimpleTextEncoder(nn.Module):
    """简化文本编码器：Embedding + 池化 + 投影。"""

    def __init__(self, vocab_size, embed_dim, out_dim):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, embed_dim)
        self.proj = nn.Linear(embed_dim, out_dim)

    def forward(self, token_ids):
        # token_ids: (B, L) -> (B, out_dim)
        x = self.emb(token_ids).mean(dim=1)  # 平均池化
        return self.proj(x)


# ---------- 3. 简化版 CLIP ----------
class SimpleCLIP(nn.Module):
    def __init__(self, vocab_size, embed_dim, out_dim):
        super().__init__()
        self.image_encoder = SimpleImageEncoder(out_dim)
        self.text_encoder = SimpleTextEncoder(vocab_size, embed_dim, out_dim)
        # 可学习的温度参数（logit_scale = 1/tau）
        self.logit_scale = nn.Parameter(torch.ones([]) * 2.6591)  # log(1/0.07)

    def forward(self, images, token_ids):
        v = self.image_encoder(images)  # (B, D)
        t = self.text_encoder(token_ids)  # (B, D)
        # L2 归一化
        v = F.normalize(v, dim=-1)
        t = F.normalize(t, dim=-1)
        logit_scale = self.logit_scale.exp().clamp(max=100)
        # 相似度矩阵
        logits = logit_scale * (v @ t.t())  # (B, B)
        return logits, v, t


def clip_loss(logits):
    """对称 InfoNCE 损失。"""
    labels = torch.arange(logits.size(0), device=logits.device)
    loss_i2t = F.cross_entropy(logits, labels)  # 图像到文本
    loss_t2i = F.cross_entropy(logits.t(), labels)  # 文本到图像
    return (loss_i2t + loss_t2i) / 2


# ---------- 4. 合成图文对数据 ----------
def make_image_text_pairs(n_classes=4, img_size=32, n_per_class=20):
    """生成合成图文对：每类对应一种图形 + 一段文本描述。"""
    # 文本描述：每类用一组关键词
    class_words = {
        0: ["方块", "左上"],
        1: ["方块", "右下"],
        2: ["圆形", "中间"],
        3: ["十字", "中心"],
    }
    # 词表
    vocab = set()
    for words in class_words.values():
        vocab.update(words)
    vocab = sorted(vocab)
    word2id = {w: i for i, w in enumerate(vocab)}

    images = []
    texts = []
    labels = []
    for c in range(n_classes):
        for _ in range(n_per_class):
            img = torch.zeros(1, img_size, img_size)
            if c == 0:  # 左上方块
                s = torch.randint(8, 12, (1,)).item()
                img[0, 2 : 2 + s, 2 : 2 + s] = 0.8
            elif c == 1:  # 右下方块
                s = torch.randint(8, 12, (1,)).item()
                img[0, img_size - 2 - s : img_size - 2, img_size - 2 - s : img_size - 2] = 0.8
            elif c == 2:  # 中间圆形
                r = 6
                cx = cy = img_size // 2
                for i in range(img_size):
                    for j in range(img_size):
                        if (i - cy) ** 2 + (j - cx) ** 2 <= r ** 2:
                            img[0, i, j] = 0.8
            else:  # 中心十字
                img[0, img_size // 2 - 3 : img_size // 2 + 3, 4 : img_size - 4] = 0.8
                img[0, 4 : img_size - 4, img_size // 2 - 3 : img_size // 2 + 3] = 0.8
            img += torch.randn_like(img) * 0.05

            # 文本：用类别词构成
            words = class_words[c]
            token_ids = [word2id[w] for w in words]

            images.append(img)
            texts.append(token_ids)
            labels.append(c)

    return images, texts, labels, word2id


def main():
    torch.manual_seed(0)
    print("=" * 60)
    print("1. 构建合成图文对数据")
    images, texts, labels, word2id = make_image_text_pairs(
        n_classes=4, img_size=32, n_per_class=20
    )
    print(f"  样本数: {len(images)}  类别数: 4")
    print(f"  词表: {word2id}")
    print(f"  图像 shape: {tuple(images[0].shape)}")
    print(f"  文本示例: {texts[0]}  标签: {labels[0]}")

    vocab_size = len(word2id) + 1  # 留一个 padding id
    out_dim = 32
    embed_dim = 16

    model = SimpleCLIP(vocab_size, embed_dim, out_dim)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    print("=" * 60)
    print("2. 训练 CLIP（对比学习）")
    batch_size = 16
    n_epochs = 50

    for epoch in range(n_epochs):
        # 打乱
        idx = torch.randperm(len(images))
        total_loss = 0.0
        total_acc = 0.0
        n_batch = 0
        for i in range(0, len(idx), batch_size):
            batch_idx = idx[i : i + batch_size]
            if len(batch_idx) < 2:
                continue
            # 凑齐 batch_size（循环填充）
            while len(batch_idx) < batch_size:
                batch_idx = torch.cat([batch_idx, batch_idx[:1]])

            imgs = torch.stack([images[j] for j in batch_idx])  # (B, 1, 32, 32)
            # 文本对齐到相同长度（用 0 padding）
            max_len = max(len(texts[j]) for j in batch_idx)
            tok = torch.zeros(len(batch_idx), max_len, dtype=torch.long)
            for k, j in enumerate(batch_idx):
                t = texts[j]
                tok[k, : len(t)] = torch.tensor(t)

            logits, v, t = model(imgs, tok)
            loss = clip_loss(logits)
            opt.zero_grad()
            loss.backward()
            opt.step()

            total_loss += loss.item()
            # 准确率：对角线是否为每行最大
            total_acc += (logits.argmax(dim=-1) == torch.arange(len(batch_idx))).float().mean().item()
            n_batch += 1

        if epoch % 10 == 0 or epoch == n_epochs - 1:
            print(
                f"  epoch {epoch:2d}  loss={total_loss/n_batch:.4f}  "
                f"batch_acc={total_acc/n_batch:.3f}"
            )

    print("=" * 60)
    print("3. 零样本分类测试")
    model.eval()
    # 为每个类别构造 prompt 文本
    class_prompts = {
        0: ["方块", "左上"],
        1: ["方块", "右下"],
        2: ["圆形", "中间"],
        3: ["十字", "中心"],
    }
    # 编码所有类别文本
    with torch.no_grad():
        max_len = 2
        tok = torch.zeros(4, max_len, dtype=torch.long)
        for c in range(4):
            t = class_prompts[c]
            tok[c, : len(t)] = torch.tensor([word2id[w] for w in t])
        class_embs = model.text_encoder(tok)
        class_embs = F.normalize(class_embs, dim=-1)

        correct = 0
        total = 0
        for i in range(0, len(images), 8):
            batch = torch.stack(images[i : i + 8])
            v = model.image_encoder(batch)
            v = F.normalize(v, dim=-1)
            sims = v @ class_embs.t()  # (8, 4)
            preds = sims.argmax(dim=-1)
            gts = torch.tensor(labels[i : i + 8])
            correct += (preds == gts).sum().item()
            total += len(gts)
        print(f"  零样本分类准确率: {correct/total:.3f}  ({correct}/{total})")

    print("=" * 60)
    print("4. 图文检索测试")
    with torch.no_grad():
        # 用第一张图查询最相似的文本
        query_img = torch.stack(images[0:1])  # (1, 1, 32, 32)
        v = model.image_encoder(query_img)
        v = F.normalize(v, dim=-1)
        sims = v[0] @ class_embs.t()
        print(f"  查询图像（类别 {labels[0]}）与各类文本相似度:")
        for c in range(4):
            print(f"    类别 {c}: {sims[c].item():.4f}")
        print(f"  检索结果: 类别 {sims.argmax().item()}  (真值: {labels[0]})")

    print("=" * 60)
    print("演示完成 ✓  CLIP 已学会图文对齐并支持零样本分类")


if __name__ == "__main__":
    main()
