import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import sys
import os
try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    HAS_MPL = False

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from clip_style import SimpleCLIP
from contrastive_loss import clip_loss


def generate_multimodal_data(num_samples=300, vocab_size=32, seq_len=10):
    images = []
    token_ids = []
    for i in range(num_samples):
        img = torch.randn(1, 16, 16)
        tokens = torch.randint(1, vocab_size, (seq_len,))
        images.append(img)
        token_ids.append(tokens)
    return torch.stack(images), torch.stack(token_ids)


def train_clip():
    print("=== CLIP 训练演示 ===")
    vocab_size = 32
    embed_dim = 32
    out_dim = 16

    model = SimpleCLIP(vocab_size, embed_dim, out_dim)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"模型参数量: {total_params:,}")

    images, token_ids = generate_multimodal_data(300, vocab_size)
    print(f"数据集大小: {len(images)}")

    optimizer = optim.Adam(model.parameters(), lr=0.001)
    losses = []
    model.train()
    for epoch in range(30):
        perm = torch.randperm(len(images))
        total_loss = 0.0
        for i in range(0, len(images), 32):
            idx = perm[i:i+32]
            batch_images = images[idx]
            batch_tokens = token_ids[idx]
            logits = model(batch_images, batch_tokens)
            loss = clip_loss(logits)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        avg_loss = total_loss / (len(images) // 32)
        losses.append(avg_loss)
        if (epoch + 1) % 10 == 0:
            print(f"  Epoch {epoch + 1}, Loss: {avg_loss:.4f}")

    if HAS_MPL:
        plt.figure(figsize=(8, 4))
        plt.plot(losses, 'b-')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('CLIP 训练损失')
        plt.grid(True)
        plt.savefig('clip_training_loss.png', dpi=100, bbox_inches='tight')
        print("\n  训练曲线已保存: clip_training_loss.png")
        plt.close()

    model.eval()
    with torch.no_grad():
        test_i = images[:4]
        test_t = token_ids[:4]
        logits = model(test_i, test_t)
        print(f"\n  相似度矩阵对角线应为最大值:")
        for k in range(4):
            max_idx = logits[k].argmax().item()
            print(f"    样本 {k}: 最高相似度 = 样本 {max_idx} {'✓' if max_idx == k else '✗'}")


if __name__ == "__main__":
    train_clip()