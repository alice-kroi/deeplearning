---
title: "VisionTransformer"
module: "transformer"
stage: "advanced"
difficulty: "高级"
duration: "2小时"
prerequisites: ["Transformer架构", "CNN基础", "图像分类基础"]
learning_objectives:
  - "理解 ViT 如何将图像转化为序列并用 Transformer 处理"
  - "掌握图像分块（patch embedding）与分类 token（CLS）的设计"
  - "实现一个简化版 ViT 并在合成小图像上训练分类任务"
  - "对比 ViT 与 CNN 的归纳偏置差异"
status: "未开始"
created_at: "2026-08-08"
---

# VisionTransformer

> 难度：高级 | 时长：2小时 | 状态：未开始

## 学习目标

完成本课程后，你将能够：
1. 解释 ViT 把图像切分为 patch 并展平为序列的过程
2. 说明 `[CLS]` token 的作用及如何用它做分类
3. 实现 Patch Embedding（含卷积与 unfold 两种方式）并构建完整 ViT
4. 在合成小图像数据上训练 ViT 分类任务并观察 loss 下降

## 前置知识

- Transformer Encoder 结构
- CNN 卷积与图像分类基础
- 交叉熵损失与分类评估

---

## 一、概念讲解

**Vision Transformer（ViT）** 由 Dosovitskiy 等人在 2020 年提出，将 NLP 中的 Transformer 直接搬到图像领域：不再用卷积，而是把图像切成若干 patch 当作"词"，用标准 Transformer Encoder 处理。ViT 证明了在大数据预训练下，纯 Transformer 在视觉任务上能超越 CNN。

### 1.1 图像分块（Patch Embedding）

给定图像 $x \in \mathbb{R}^{H \times W \times C}$，将其切成大小为 $P \times P$ 的不重叠 patch，共 $N = HW/P^2$ 个。每个 patch 展平后经线性投影到维度 $d$：

$$
z_i = \text{Linear}(\text{flatten}(x_i)) \in \mathbb{R}^d,\quad i=1,\dots,N
$$

实现上常用一个 **卷积层**（kernel=stride=$P$）等价地完成分块 + 投影：`nn.Conv2d(C, d, kernel_size=P, stride=P)`。

### 1.2 分类 token（[CLS]）

借鉴 BERT，ViT 在 patch 序列最前面插入一个可学习的 `[CLS]` token，其最终隐状态作为整图的表示送入分类头。这样所有 patch 都能通过注意力与之交互，避免显式 pooling。

### 1.3 位置编码

patch 之间没有顺序（不像 NLP），但仍需位置编码告诉模型每个 patch 在原图中的位置。ViT 使用**可学习的一维位置嵌入**（也可用 2D）。

### 1.4 整体流程

```
图像 ──> Conv 分块 + 展平 ──> 加 [CLS] ──> 加位置编码
        ──> Transformer Encoder × L
        ──> 取 [CLS] 的输出 ──> MLP 分类头 ──> 类别
```

### 1.5 ViT vs CNN

- **CNN**：强归纳偏置（局部性、平移不变性），小数据高效
- **ViT**：几乎无归纳偏置，需大数据预训练才能超越 CNN，但容量更大、上限更高
- 现代 SOTA 视觉模型多为 ViT 变体（Swin、DeiT、MAE）

---

## 二、数学原理

设图像 $x \in \mathbb{R}^{C \times H \times W}$，patch 大小 $P$，投影维度 $d$，patch 数 $N = HW/P^2$。

**Patch Embedding**：

$$
E \in \mathbb{R}^{d \times (P^2 C)},\quad z_i = E x_i + b,\quad x_i \in \mathbb{R}^{P^2 C}
$$

序列前置 `[CLS]`：

$$
Z_0 = [z_{\text{cls}};\, z_1;\, \dots;\, z_N] + E_{\text{pos}}
$$

其中 $z_{\text{cls}} \in \mathbb{R}^d$ 为可学习 token，$E_{\text{pos}} \in \mathbb{R}^{(N+1) \times d}$ 为位置嵌入。

**Transformer 编码**：

$$
Z_l = \text{EncoderBlock}(Z_{l-1}),\quad l=1,\dots,L
$$

**分类**：

$$
y = \text{MLPHead}(Z_L^{0})
$$

$Z_L^0$ 是序列第 0 个位置（即 `[CLS]`）的输出。

**参数量估算**：patch embedding 约 $d \cdot P^2 C$，Transformer 部分约 $L \cdot (4d^2 + 8d^2) = 12 L d^2$。

---

## 三、代码实现

完整代码见 `04-VisionTransformer.py`。核心片段：

```python
import torch
import torch.nn as nn

class PatchEmbedding(nn.Module):
    """用卷积等价地完成分块 + 线性投影。"""
    def __init__(self, img_size, patch_size, in_channels, embed_dim):
        super().__init__()
        self.num_patches = (img_size // patch_size) ** 2
        # 等价于：分块 -> 展平 -> Linear
        self.proj = nn.Conv2d(in_channels, embed_dim,
                              kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        # x: (B, C, H, W) -> (B, num_patches, embed_dim)
        x = self.proj(x)               # (B, embed_dim, H/P, W/P)
        x = x.flatten(2).transpose(1, 2)  # (B, num_patches, embed_dim)
        return x

class ViT(nn.Module):
    def __init__(self, img_size, patch_size, in_channels, num_classes,
                 embed_dim, num_heads, depth, mlp_ratio=4.0):
        super().__init__()
        self.patch_embed = PatchEmbedding(img_size, patch_size, in_channels, embed_dim)
        num_patches = self.patch_embed.num_patches
        # [CLS] token + 位置嵌入
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        self.blocks = nn.ModuleList([
            EncoderBlock(embed_dim, num_heads, int(embed_dim * mlp_ratio))
            for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

    def forward(self, x):
        B = x.size(0)
        x = self.patch_embed(x)                       # (B, N, D)
        cls = self.cls_token.expand(B, -1, -1)        # (B, 1, D)
        x = torch.cat([cls, x], dim=1)                # (B, N+1, D)
        x = x + self.pos_embed
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        return self.head(x[:, 0])                     # 取 [CLS] 输出
```

**代码讲解**：
- `Conv2d(kernel=stride=P)`：一步完成分块 + 线性投影，比 unfold+Linear 更高效
- `cls_token`：`nn.Parameter` 形状 `(1,1,D)`，用 `expand` 复制到 batch
- `x[:, 0]`：取序列第 0 位（CLS）作为分类依据

---

## 四、可视化说明

```
图像 (1, 28, 28)  patch_size=7  ->  4x4=16 个 patch

   ┌──┬──┬──┬──┐
   │p0│p1│p2│p3│      展平 + 投影
   ├──┼──┼──┼──┤      ─────────────>  序列: [p0, p1, ..., p15]  shape (16, D)
   │p4│p5│p6│p7│                              │
   ├──┼──┼──┼──┤                       前置 [CLS]
   │p8│p9│p10│p11│                             │
   ├──┼──┼──┼──┤                       + 位置编码
   │p12│p13│p14│p15│                            │
   └──┴──┴──┴──┘                       [CLS, p0, p1, ..., p15]  shape (17, D)
                                              │
                                       Transformer × L
                                              │
                                       取 [CLS] 输出
                                              │
                                        MLP -> 类别 logits
```

---

## 五、常见问题与陷阱

1. **patch_size 不能整除 img_size**：会导致 patch 数出错，务必保证 `H % P == 0`。
2. **忘记 [CLS] token**：若不加 CLS，需用全局平均池化代替，但效果通常略差。
3. **位置嵌入维度不匹配**：加上 CLS 后序列长度为 `num_patches + 1`，位置嵌入维度要对应。
4. **小数据训练 ViT 困难**：ViT 缺乏归纳偏置，小数据上易过拟合，需要强增广或预训练。
5. **初始化不当**：`cls_token` 和 `pos_embed` 通常初始化为 0 或截断正态，过大易训练不稳。

---

## 六、实践练习

完成以下练习巩固所学内容：

1. **替换 Patch Embedding**（🟢入门）：用 `unfold` + `Linear` 替换 `Conv2d` 实现 Patch Embedding，验证结果一致。
2. **CLS vs 全局池化**（🟡进阶）：去掉 CLS token，改用对所有 patch 输出做平均池化，对比两种方式在分类上的表现。
3. **数据增广必要性**（🔴高级）：在合成数据上人为减少样本量，对比 ViT 与简单 CNN 的过拟合速度，分析归纳偏置差异。

---

## 七、小结

本节核心要点：
- ViT 把图像切成 patch 当作序列，用标准 Transformer 处理
- Patch Embedding 可用 `Conv2d(kernel=stride=P)` 一步完成
- `[CLS]` token + 位置嵌入后送入 Transformer Encoder，取 CLS 输出分类
- ViT 弱归纳偏置，需大数据预训练，但上限高、扩展性好

---

## 八、扩展阅读

- 📄 **论文**：[An Image is Worth 16x16 Words (ViT)](https://arxiv.org/abs/2010.11929) - ViT 原始论文
- 📄 **论文**：[Swin Transformer](https://arxiv.org/abs/2103.14030) - 分层视觉 Transformer
- 📄 **论文**：[Masked Autoencoders Are Scalable Vision Learners (MAE)](https://arxiv.org/abs/2111.06377) - 视觉自监督预训练
- ➡️ **下一节**：[GAN原理与训练](../generative/01-GAN原理与训练.md)
