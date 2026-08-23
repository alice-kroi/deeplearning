import torch
import torch.nn as nn


class PatchEmbedding(nn.Module):
    def __init__(self, img_size, patch_size, in_channels, embed_dim):
        super().__init__()
        self.num_patches = (img_size // patch_size) ** 2
        self.proj = nn.Conv2d(in_channels, embed_dim,
                              kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        x = self.proj(x)
        x = x.flatten(2).transpose(1, 2)
        return x


if __name__ == "__main__":
    print("=== Patch Embedding 演示 ===")
    img_size, patch_size, in_channels, embed_dim = 28, 7, 1, 16
    pe = PatchEmbedding(img_size, patch_size, in_channels, embed_dim)
    x = torch.randn(2, in_channels, img_size, img_size)
    patches = pe(x)
    print(f"输入图像: {list(x.shape)}")
    print(f"Patch 数量: {pe.num_patches}")
    print(f"Patch Embedding 输出: {list(patches.shape)}")

    print("\n=== CLS Token 演示 ===")
    cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
    B = x.size(0)
    cls = cls_token.expand(B, -1, -1)
    print(f"CLS Token 扩展后: {list(cls.shape)}")
    x_cat = torch.cat([cls, patches], dim=1)
    print(f"拼接后序列: {list(x_cat.shape)}")