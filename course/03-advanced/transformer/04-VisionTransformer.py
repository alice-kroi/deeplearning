"""Vision Transformer (ViT) 实现：在合成小图像分类任务上训练。
运行：python 04-VisionTransformer.py
依赖：torch（CPU 即可，秒级运行）
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------- 复用注意力与 FFN ----------
def scaled_dot_product_attention(Q, K, V, mask=None):
    d_k = Q.size(-1)
    scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(d_k)
    if mask is not None:
        scores = scores.masked_fill(mask == 0, float("-inf"))
    attn = F.softmax(scores, dim=-1)
    return torch.matmul(attn, V), attn


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_k = d_model // num_heads
        self.num_heads = num_heads
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)

    def forward(self, x, mask=None):
        B, N, D = x.shape
        Q = self.W_q(x).view(B, N, self.num_heads, self.d_k).transpose(1, 2)
        K = self.W_k(x).view(B, N, self.num_heads, self.d_k).transpose(1, 2)
        V = self.W_v(x).view(B, N, self.num_heads, self.d_k).transpose(1, 2)
        out, attn = scaled_dot_product_attention(Q, K, V, mask)
        out = out.transpose(1, 2).contiguous().view(B, N, D)
        return self.W_o(out), attn


class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )

    def forward(self, x):
        return self.net(x)


class EncoderBlock(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = MultiHeadAttention(d_model, num_heads)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = FeedForward(d_model, d_ff, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        B, N, D = x.shape
        h = self.norm1(x)
        Qh = self.attn.W_q(h).view(B, N, self.attn.num_heads, self.attn.d_k).transpose(1, 2)
        Kh = self.attn.W_k(h).view(B, N, self.attn.num_heads, self.attn.d_k).transpose(1, 2)
        Vh = self.attn.W_v(h).view(B, N, self.attn.num_heads, self.attn.d_k).transpose(1, 2)
        attn_out, _ = scaled_dot_product_attention(Qh, Kh, Vh, mask)
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, N, D)
        x = x + self.drop(self.attn.W_o(attn_out))
        x = x + self.drop(self.ff(self.norm2(x)))
        return x


# ---------- 1. Patch Embedding ----------
class PatchEmbedding(nn.Module):
    """用卷积等价地完成分块 + 线性投影。"""

    def __init__(self, img_size, patch_size, in_channels, embed_dim):
        super().__init__()
        assert img_size % patch_size == 0, "img_size 必须能被 patch_size 整除"
        self.num_patches = (img_size // patch_size) ** 2
        self.proj = nn.Conv2d(
            in_channels, embed_dim, kernel_size=patch_size, stride=patch_size
        )

    def forward(self, x):
        # x: (B, C, H, W) -> (B, num_patches, embed_dim)
        x = self.proj(x)  # (B, embed_dim, H/P, W/P)
        x = x.flatten(2).transpose(1, 2)  # (B, num_patches, embed_dim)
        return x


# ---------- 2. Vision Transformer ----------
class ViT(nn.Module):
    def __init__(
        self,
        img_size=28,
        patch_size=7,
        in_channels=1,
        num_classes=4,
        embed_dim=32,
        num_heads=4,
        depth=2,
        mlp_ratio=4.0,
    ):
        super().__init__()
        self.patch_embed = PatchEmbedding(img_size, patch_size, in_channels, embed_dim)
        num_patches = self.patch_embed.num_patches
        # [CLS] token + 位置嵌入（可学习）
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        self.blocks = nn.ModuleList(
            [
                EncoderBlock(embed_dim, num_heads, int(embed_dim * mlp_ratio))
                for _ in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)
        # 初始化
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def forward(self, x):
        B = x.size(0)
        x = self.patch_embed(x)  # (B, N, D)
        cls = self.cls_token.expand(B, -1, -1)  # (B, 1, D)
        x = torch.cat([cls, x], dim=1)  # (B, N+1, D)
        x = x + self.pos_embed
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        # 取 [CLS] 输出做分类
        return self.head(x[:, 0])


# ---------- 3. 合成图像数据 ----------
def make_synthetic_dataset(n_per_class=80, img_size=28, num_classes=4):
    """生成简单的合成图像：每类是一个固定形状/位置。"""
    X, y = [], []
    for c in range(num_classes):
        for _ in range(n_per_class):
            img = torch.zeros(1, img_size, img_size)
            if c == 0:  # 左上角方块
                img[0, 2:10, 2:10] = 1.0
            elif c == 1:  # 右下角方块
                img[0, 18:26, 18:26] = 1.0
            elif c == 2:  # 中心十字
                img[0, 12:16, 8:20] = 1.0
                img[0, 8:20, 12:16] = 1.0
            else:  # 对角线
                for i in range(4, 24):
                    img[0, i, i] = 1.0
            # 加少量噪声
            img += torch.randn_like(img) * 0.05
            X.append(img)
            y.append(c)
    X = torch.stack(X)
    y = torch.tensor(y)
    # 打乱
    perm = torch.randperm(len(X))
    return X[perm], y[perm]


def main():
    torch.manual_seed(0)
    print("=" * 60)
    print("1. Patch Embedding 测试")
    pe = PatchEmbedding(img_size=28, patch_size=7, in_channels=1, embed_dim=32)
    x = torch.randn(2, 1, 28, 28)
    out = pe(x)
    print(f"  输入: {tuple(x.shape)}  输出: {tuple(out.shape)}  num_patches={pe.num_patches}")

    print("=" * 60)
    print("2. ViT 在合成图像分类任务上训练")
    X, y = make_synthetic_dataset(n_per_class=80, img_size=28, num_classes=4)
    n_train = int(len(X) * 0.8)
    X_train, y_train = X[:n_train], y[:n_train]
    X_test, y_test = X[n_train:], y[n_train:]
    print(f"  训练集: {len(X_train)}  测试集: {len(X_test)}")

    model = ViT(
        img_size=28,
        patch_size=7,
        in_channels=1,
        num_classes=4,
        embed_dim=32,
        num_heads=4,
        depth=2,
    )
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)

    batch_size = 32
    for epoch in range(20):
        model.train()
        perm = torch.randperm(len(X_train))
        total_loss = 0
        for i in range(0, len(X_train), batch_size):
            idx = perm[i : i + batch_size]
            xb, yb = X_train[idx], y_train[idx]
            logits = model(xb)
            loss = F.cross_entropy(logits, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total_loss += loss.item() * len(idx)
        if epoch % 4 == 0 or epoch == 19:
            # 测试集准确率
            model.eval()
            with torch.no_grad():
                logits = model(X_test)
                acc = (logits.argmax(dim=-1) == y_test).float().mean().item()
            print(
                f"  epoch {epoch:2d}  loss={total_loss/len(X_train):.4f}  test_acc={acc:.3f}"
            )

    print("=" * 60)
    print("3. 查看一个样本的预测")
    model.eval()
    with torch.no_grad():
        s = X_test[0:1]
        logits = model(s)
        print(f"  真实标签: {y_test[0].item()}  预测: {logits.argmax().item()}")
        print(f"  logits: {logits[0].tolist()}")

    print("=" * 60)
    print("演示完成 ✓  ViT 在合成图像分类任务上已收敛")


if __name__ == "__main__":
    main()
