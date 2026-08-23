import torch
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from clip_style import SimpleCLIP
from contrastive_loss import clip_loss
from multimodal_demo import train_clip


def main():
    print("=" * 60)
    print("  多模态模型 — 完整演示")
    print("=" * 60)
    print("\n【1】CLIP 双塔编码器")
    print("=" * 60)
    vocab_size, embed_dim, out_dim = 32, 16, 32
    model = SimpleCLIP(vocab_size, embed_dim, out_dim)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  参数量: {total_params:,}")
    images = torch.randn(4, 1, 16, 16)
    tokens = torch.randint(1, vocab_size, (4, 10))
    logits = model(images, tokens)
    print(f"  相似度矩阵: {list(logits.shape)}")

    print("\n【2】对比损失")
    print("=" * 60)
    loss = clip_loss(logits)
    print(f"  CLIP 损失: {loss.item():.4f}")

    print("\n【3】CLIP 训练")
    print("=" * 60)
    train_clip()

    print("\n" + "=" * 60)
    print("  所有演示完成！")
    print("=" * 60)


if __name__ == "__main__":
    main()