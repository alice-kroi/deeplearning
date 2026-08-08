---
title: "Transformer架构"
module: "transformer"
stage: "advanced"
difficulty: "进阶"
duration: "3小时"
prerequisites: ["注意力机制", "LayerNorm与残差连接", "PyTorch基础"]
learning_objectives:
  - "理解 Transformer 完整 Encoder/Decoder block 的组成与数据流"
  - "掌握 Post-Norm 与 Pre-Norm 的差异及 LayerNorm 的作用"
  - "理解残差连接对深层 Transformer 训练的意义"
  - "能够从零实现一个 mini-Transformer 并在小任务上训练"
status: "未开始"
created_at: "2026-08-08"
---

# Transformer架构

> 难度：进阶 | 时长：3小时 | 状态：未开始

## 学习目标

完成本课程后，你将能够：
1. 画出 Transformer Encoder/Decoder block 的结构图，说明每一层的作用
2. 解释 LayerNorm 与残差连接为何能让深层网络稳定训练
3. 区分 Post-Norm 与 Pre-Norm，说明各自优劣
4. 从零实现一个 mini-Transformer，在"序列复制"任务上完成训练

## 前置知识

- 注意力机制（Self-Attention、Multi-Head）
- Layer Normalization、残差连接
- 词嵌入（Embedding）基础

---

## 一、概念讲解

**Transformer** 是 2017 年 Vaswani 等人提出的纯注意力模型，摒弃了 RNN/CNN 的循环与卷积结构，完全依靠 Self-Attention 建模序列依赖。它由**编码器（Encoder）**与**解码器（Decoder）**两部分组成。

### 1.1 整体结构

```
输入序列 ──> Embedding + 位置编码 ──> [Encoder × N] ──> 记忆 K,V
                                                        │
输出序列（右移）──> Embedding + 位置编码 ──> [Decoder × N] ──> Linear + Softmax ──> 概率
```

- 编码器：自注意力 + 前馈网络（FFN）
- 解码器：掩码自注意力 + 交叉注意力 + 前馈网络

### 1.2 Encoder Block

每个 Encoder Block 由两个子层组成：

1. **Multi-Head Self-Attention**
2. **Position-wise Feed-Forward Network（FFN）**：两层线性变换中间夹 ReLU/GELU

每个子层都包裹 **残差连接 + LayerNorm**：

$$
\text{out} = \text{LayerNorm}(x + \text{Sublayer}(x)) \quad \text{(Post-Norm)}
$$

### 1.3 Decoder Block

Decoder Block 比 Encoder 多一个子层：

1. **Masked Multi-Head Self-Attention**：用因果掩码防止看到未来
2. **Cross-Attention**：Query 来自解码器，Key/Value 来自编码器输出
3. **FFN**

### 1.4 LayerNorm 与残差连接

- **LayerNorm**：对每个样本的特征维归一化，使各层激活分布稳定，缓解内部协变量偏移
- **残差连接**：让梯度能"绕过"子层直接回传，是训练深层网络的关键

**Pre-Norm vs Post-Norm**：

$$
\text{Pre-Norm}: \text{out} = x + \text{Sublayer}(\text{LayerNorm}(x))
$$

Post-Norm 训练更难、需 warmup；Pre-Norm 训练更稳定，现代大模型多采用 Pre-Norm。

### 1.5 前馈网络（FFN）

$$
\text{FFN}(x) = \text{GELU}(x W_1 + b_1) W_2 + b_2
$$

通常 $d_{ff} = 4 d_{model}$，对每个位置独立施加相同的变换。

---

## 二、数学原理

**Encoder Block（Post-Norm）**：

$$
z = \text{LayerNorm}(x + \text{MHA}(x))
$$

$$
\text{out} = \text{LayerNorm}(z + \text{FFN}(z))
$$

**Decoder Block**：

$$
z_1 = \text{LayerNorm}(x + \text{MaskedMHA}(x))
$$

$$
z_2 = \text{LayerNorm}(z_1 + \text{CrossAttn}(z_1, \text{enc\_out}))
$$

$$
\text{out} = \text{LayerNorm}(z_2 + \text{FFN}(z_2))
$$

**LayerNorm 公式**：对向量 $x \in \mathbb{R}^d$，

$$
\mu = \frac{1}{d}\sum_i x_i,\quad \sigma^2 = \frac{1}{d}\sum_i (x_i-\mu)^2
$$

$$
\text{LN}(x)_i = \gamma \cdot \frac{x_i - \mu}{\sqrt{\sigma^2 + \epsilon}} + \beta
$$

其中 $\gamma, \beta$ 为可学习参数。

**FFN 参数量**：$2 \cdot d_{model} \cdot d_{ff} = 2 \cdot d \cdot 4d = 8d^2$，是 Transformer 中参数量最大的部分之一。

---

## 三、代码实现

完整代码见 `02-Transformer架构.py`。核心片段：

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

# 前馈网络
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

# Pre-Norm Encoder Block
class EncoderBlock(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = MultiHeadAttention(d_model, num_heads)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = FeedForward(d_model, d_ff, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        # Pre-Norm: x + Sublayer(LN(x))
        x = x + self.drop(self.attn(self.norm1(x))[0])
        x = x + self.drop(self.ff(self.norm2(x)))
        return x

# mini-Transformer
class MiniTransformer(nn.Module):
    def __init__(self, vocab_size, d_model, num_heads, d_ff, num_layers, max_len=128):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.blocks = nn.ModuleList([
            EncoderBlock(d_model, num_heads, d_ff) for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, idx):
        B, N = idx.shape
        pos = torch.arange(N, device=idx.device).unsqueeze(0)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        for blk in self.blocks:
            x = blk(x)
        return self.head(self.norm(x))
```

**代码讲解**：
- `FeedForward`：Position-wise FFN，对每个位置独立变换
- `EncoderBlock`：采用 Pre-Norm，训练更稳定
- `MiniTransformer`：使用可学习位置嵌入，更适合小模型；最后用 `LayerNorm` 稳定输出

---

## 四、可视化说明

```
Encoder Block（Pre-Norm）数据流：

        x ────────────────────────┐
        │                          │
   LayerNorm                       │
        │                          │
   MultiHeadAttn                   │
        │                          │
     Dropout                       │
        │                          │
        └────── + ◀────────────────┘  （残差）
                 │
                 ├──> x' ────────────────────────┐
                 │                                │
            LayerNorm                             │
                 │                                │
              FeedForward                         │
                 │                                │
              Dropout                             │
                 │                                │
                 └────── + ◀──────────────────────┘  （残差）
                          │
                        输出

Decoder Block 额外有：
   [MaskedSelfAttn] -> [CrossAttn(Q来自dec, KV来自enc)] -> [FFN]
```

---

## 五、常见问题与陷阱

1. **Post-Norm 不加 warmup 训练崩溃**：深层 Post-Norm 训练初期梯度不稳定，需要学习率 warmup。
2. **残差维度不匹配**：子层输出维度必须等于输入维度才能相加；若不等需投影。
3. **Dropout 过大**：Transformer 对 dropout 敏感，0.1 是常用值，过大收敛困难。
4. **忘记最终的 LayerNorm**：Pre-Norm 结构在输出前需再过一次 LayerNorm。
5. **位置嵌入超出 max_len**：序列长度超过 `max_len` 时位置嵌入越界报错。

---

## 六、实践练习

完成以下练习巩固所学内容：

1. **Post-Norm vs Pre-Norm**（🟢入门）：实现两种归一化方式的 EncoderBlock，对比训练初期的 loss 曲线。
2. **序列复制任务**（🟡进阶）：构造输入为随机 token 序列、目标为同一序列的复制任务，训练 mini-Transformer 直到 loss 收敛。
3. **完整 Decoder**（🔴高级）：扩展代码，加入带 Cross-Attention 的 Decoder Block，实现一个 Encoder-Decoder 翻译模型（合成数据）。

---

## 七、小结

本节核心要点：
- Transformer 由 Encoder/Decoder Block 堆叠而成，核心是注意力 + FFN
- 每个子层用残差连接 + LayerNorm 包裹，Pre-Norm 更稳定
- FFN 提供非线性变换，是参数量大头
- 残差连接让深层网络梯度能流通，是训练成功的关键

---

## 八、扩展阅读

- 📄 **论文**：[Attention Is All You Need](https://arxiv.org/abs/1706.03762) - 原始 Transformer 论文
- 📄 **论文**：[On Layer Normalization in the Transformer Architecture](https://arxiv.org/abs/2002.04745) - Pre-Norm vs Post-Norm 分析
- 📖 **博客**：[The Annotated Transformer (Harvard NLP)](http://nlp.seas.harvard.edu/2018/04/03/attention.html) - 逐行注释的 Transformer 实现
- ➡️ **下一节**：[BERT与GPT](./03-BERT与GPT.md)
