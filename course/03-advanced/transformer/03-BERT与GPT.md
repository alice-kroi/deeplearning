---
title: "BERT与GPT"
module: "transformer"
stage: "advanced"
difficulty: "高级"
duration: "2.5小时"
prerequisites: ["Transformer架构", "注意力机制", "语言模型基础"]
learning_objectives:
  - "理解 BERT 的 MLM/NSP 预训练目标与 Encoder-only 架构"
  - "理解 GPT 的自回归语言建模与 Decoder-only 架构"
  - "掌握预训练-微调范式，能解释为何优于从零训练"
  - "用合成数据演示 BERT 的 MLM 训练与 GPT 的自回归生成"
status: "未开始"
created_at: "2026-08-08"
---

# BERT与GPT

> 难度：高级 | 时长：2.5小时 | 状态：未开始

## 学习目标

完成本课程后，你将能够：
1. 区分 Encoder-only（BERT）、Decoder-only（GPT）、Encoder-Decoder（T5）三类 Transformer
2. 解释掩码语言模型（MLM）与下一句预测（NSP）的训练机制
3. 描述自回归语言模型（LM）的目标函数与生成过程
4. 在合成数据上演示 BERT 的 MLM 训练与 GPT 的因果语言建模

## 前置知识

- Transformer Encoder/Decoder 结构
- Softmax 与交叉熵损失
- 词嵌入与词表

---

## 一、概念讲解

**BERT**（Bidirectional Encoder Representations from Transformers）与 **GPT**（Generative Pre-trained Transformer）是预训练语言模型的两大代表路线，都基于 Transformer，但预训练目标截然不同。

### 1.1 BERT：双向 Encoder

BERT 只使用 Transformer 的 Encoder 部分，每个 token 能同时看到左右上下文（双向）。它通过两个预训练任务学习：

- **MLM（Masked Language Modeling，掩码语言模型）**：随机 mask 掉输入中 15% 的 token，让模型根据上下文预测被 mask 的 token
- **NSP（Next Sentence Prediction，下一句预测）**：判断两个句子是否相邻（二分类）

MLM 让 BERT 学到深层双向表示，适合理解类任务（分类、问答、NER）。

### 1.2 GPT：自回归 Decoder

GPT 只使用 Transformer 的 Decoder 部分（去掉 cross-attention），采用**因果掩码**：每个 token 只能看到左侧的 token。预训练目标是**标准的语言模型**：给定前 $t-1$ 个 token，预测第 $t$ 个 token。

$$
P(w_1, \dots, w_T) = \prod_{t=1}^T P(w_t \mid w_1, \dots, w_{t-1})
$$

GPT 适合生成类任务（对话、续写、代码生成）。

### 1.3 预训练-微调范式

1. **预训练**：在大规模无标注语料上学习通用表示（MLM 或 LM）
2. **微调**：在下游有标注任务上用少量数据 + 小学习率调整参数
3. **Prompt/In-context**：现代 GPT 通过 prompt 直接零样本/少样本推理，不再微调

这种范式优势：预训练一次成本高，但微调成本低、效果好；通用表示可迁移到多种下游任务。

### 1.4 架构对比

| 维度 | BERT | GPT | T5 |
|------|------|-----|----|
| 架构 | Encoder-only | Decoder-only | Encoder-Decoder |
| 注意力 | 双向 | 单向（因果） | enc双向 / dec单向 |
| 预训练 | MLM + NSP | 自回归 LM | 去噪 seq2seq |
| 擅长 | 理解 | 生成 | 翻译/摘要 |

---

## 二、数学原理

**GPT 自回归目标**：

$$
\mathcal{L}_{\text{LM}} = -\frac{1}{T}\sum_{t=1}^T \log P(w_t \mid w_{<t}; \theta)
$$

预测分布通过 softmax：

$$
P(w_t \mid w_{<t}) = \text{softmax}(W_e h_t)
$$

其中 $h_t$ 是 Decoder 第 $t$ 个位置的隐状态，$W_e$ 是与词嵌入共享的输出投影。

**BERT MLM 目标**：设被 mask 的位置集合为 $M$，

$$
\mathcal{L}_{\text{MLM}} = -\frac{1}{|M|}\sum_{i \in M} \log P(w_i \mid \tilde{w}; \theta)
$$

其中 $\tilde{w}$ 是 mask 后的序列。注意 BERT 在所有 mask 位置同时预测，但每个 mask 只看其他未 mask 位置。

**BERT 的特殊 token**：`[CLS]`（句首，用于分类）、`[SEP]`（句分隔）、`[MASK]`（占位）。

---

## 三、代码实现

完整代码见 `03-BERT与GPT.py`。核心片段：

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

# GPT 风格：Decoder-only 语言模型
class MiniGPT(nn.Module):
    def __init__(self, vocab_size, d_model, num_heads, d_ff, num_layers, max_len):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.blocks = nn.ModuleList([
            DecoderBlock(d_model, num_heads, d_ff) for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, idx):
        B, N = idx.shape
        pos = torch.arange(N, device=idx.device).unsqueeze(0)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        mask = torch.tril(torch.ones(N, N, device=idx.device))
        for blk in self.blocks:
            x = blk(x, mask)
        return self.head(self.norm(x))

# BERT 风格：Encoder-only，预测被 mask 的 token
class MiniBERT(nn.Module):
    def __init__(self, vocab_size, d_model, num_heads, d_ff, num_layers, max_len):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.blocks = nn.ModuleList([
            EncoderBlock(d_model, num_heads, d_ff) for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, idx):
        B, N = idx.shape
        pos = torch.arange(N, device=idx.device).unsqueeze(0)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        for blk in self.blocks:
            x = blk(x)  # 双向，无掩码
        return self.head(self.norm(x))

# MLM 训练：随机 mask 15% 的 token
def random_mask(tokens, mask_id, vocab_size, mask_prob=0.15):
    mask = torch.rand_like(tokens.float()) < mask_prob
    masked = tokens.clone()
    masked[mask] = mask_id
    return masked, mask
```

**代码讲解**：
- `MiniGPT`：用 `torch.tril` 生成因果掩码，每个位置只看左侧
- `MiniBERT`：无掩码，每个位置看到全部（双向）
- `random_mask`：将被选中的位置替换为 `[MASK]`，目标仍是原 token

---

## 四、可视化说明

```
GPT 自回归（因果注意力，N=4）：
       t0   t1   t2   t3
  t0 [  ✓    ✗    ✗    ✗ ]   t0 只能看自己
  t1 [  ✓    ✓    ✗    ✗ ]   t1 看 t0, t1
  t2 [  ✓    ✓    ✓    ✗ ]
  t3 [  ✓    ✓    ✓    ✓ ]

BERT MLM（双向注意力，N=4）：
       t0   t1   t2   t3
  t0 [  ✓    ✓    ✓    ✓ ]   全部可见
  t1 [  ✓    ✓    ✓    ✓ ]
  t2 [  ✓    ✓    ✓    ✓ ]
  t3 [  ✓    ✓    ✓    ✓ ]

  输入:  [The]  [cat]  [MASK]  [on]  [mat]
  目标:                  [sat]
  （[MASK] 位置根据左右上下文预测）

预训练-微调流程：
  无标注语料 ──> [预训练 MLM/LM] ──> 通用模型 ──> [微调] ──> 下游任务
                                                       │
                                          少量标注 + 小学习率
```

---

## 五、常见问题与陷阱

1. **BERT 不能直接做生成**：BERT 是双向的，无法按顺序自回归生成；生成需用 MASK 逐步填充（难且低效）。
2. **GPT 不能看到右侧上下文**：做理解任务时性能略逊于 BERT，但可通过 prompt 缓解。
3. **MLM 的 80/10/10 规则**：被选中的 15% 中，80% 替换为 `[MASK]`，10% 替换为随机 token，10% 保持不变——防止模型只依赖 `[MASK]` 标记。
4. **微调学习率过大**：预训练模型已收敛，微调学习率应为预训练的 1/10 到 1/100。
5. **共享 embedding 与输出投影**：GPT 通常令输出投影 = 词嵌入转置，能减少参数且提升效果。

---

## 六、实践练习

完成以下练习巩固所学内容：

1. **MLM 实现**（🟢入门）：在合成序列上实现随机 mask，训练 MiniBERT 直到能预测被 mask 的 token。
2. **自回归生成**（🟡进阶）：训练 MiniGPT 后，实现贪心采样从 `[BOS]` 开始逐 token 生成 8 个 token。
3. **微调实验**（🔴高级）：先在任务 A 上预训练 GPT，再在任务 B（数据少）上微调，对比直接在 B 上从零训练的效果。

---

## 七、小结

本节核心要点：
- BERT 是 Encoder-only + MLM，双向理解；GPT 是 Decoder-only + 自回归 LM，单向生成
- 预训练-微调范式以一次预训练成本换取多任务的高效迁移
- 因果掩码让 GPT 可自回归生成；BERT 双向注意力适合理解任务
- MLM 的 80/10/10 规则防止模型过度依赖 `[MASK]` 标记

---

## 八、扩展阅读

- 📄 **论文**：[BERT: Pre-training of Deep Bidirectional Transformers](https://arxiv.org/abs/1810.04805) - BERT 原始论文
- 📄 **论文**：[Language Models are Few-Shot Learners (GPT-3)](https://arxiv.org/abs/2005.14165) - GPT-3 与 in-context learning
- 📄 **论文**：[Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer (T5)](https://arxiv.org/abs/1910.10683) - 统一 seq2seq 范式
- ➡️ **下一节**：[VisionTransformer](./04-VisionTransformer.md)
