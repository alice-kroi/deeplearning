import torch
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from patch_embedding import PatchEmbedding
from vit import ViT


def demo_patch_embedding():
    print("=" * 60)
    print("【1】Patch Embedding")
    print("=" * 60)
    img_size, patch_size, in_channels, embed_dim = 28, 7, 1, 16
    pe = PatchEmbedding(img_size, patch_size, in_channels, embed_dim)
    x = torch.randn(2, in_channels, img_size, img_size)
    patches = pe(x)
    print(f"  输入: {list(x.shape)}")
    print(f"  Patch 数量: {pe.num_patches} (28/7=4, 4*4=16)")
    print(f"  输出: {list(patches.shape)}")


def demo_vit():
    print("\n" + "=" * 60)
    print("【2】完整 ViT")
    print("=" * 60)
    img_size, patch_size, in_channels = 28, 7, 1
    num_classes = 3
    embed_dim, num_heads, depth = 16, 4, 2
    model = ViT(img_size, patch_size, in_channels, num_classes,
                embed_dim, num_heads, depth)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  参数量: {total_params:,}")
    x = torch.randn(2, in_channels, img_size, img_size)
    logits = model(x)
    print(f"  输入: {list(x.shape)}")
    print(f"  输出: {list(logits.shape)}")
    print(f"  预测: {logits.argmax(dim=-1).tolist()}")


def main():
    print("=" * 60)
    print("  Vision Transformer — 完整演示")
    print("=" * 60)
    demo_patch_embedding()
    demo_vit()

    print("\n" + "=" * 60)
    print("【3】图像分类任务训练")
    print("=" * 60)
    from image_classification import train_vit
    train_vit()

    print("\n" + "=" * 60)
    print("  所有演示完成！")
    print("=" * 60)


if __name__ == "__main__":
    main()