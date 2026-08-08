---
title: "Seq2Seq与注意力"
module: "rnn"
stage: "core"
difficulty: "高级"
duration: "3小时"
prerequisites: ["LSTM与GRU", "PyTorch基础", "激活函数与损失函数"]
learning_objectives:
  - "理解 Encoder-Decoder 架构及其在序列到序列任务中的应用"
  - "掌握 Bahdanau 注意力机制的工作原理与计算流程"
  - "对比 Luong 注意力与 Bahdanau 注意力的差异"
  - "在合成"翻译"任务上实现并训练带注意力的 Seq2Seq 模型"
status: "未开始"
created_at: "2026-08-08"
---

# Seq2Seq与注意力

> 难度：高级 | 时长：3小时 | 状态：未开始

## 学习目标

完成本课程后，你将能够：
1. 描述 Encoder-Decoder 架构如何处理变长输入与输出
2. 解释 Bahdanau 注意力如何让解码器"关注"输入序列的不同位置
3. 用 PyTorch 实现带注意力的 Seq2Seq 模型
4. 在合成"翻译"任务上训练模型并可视化注意力权重

## 前置知识

- LSTM 与 GRU 的内部机制
- 序列分类任务流程
- 交叉熵损失与 teacher forcing

---

## 一、概念讲解

### 1.1 Seq2Seq 任务

**序列到序列（Sequence-to-Sequence, Seq2Seq）** 任务要求把变长输入序列映射为变长输出序列，如机器翻译、文本摘要、对话生成、语音识别。

### 1.2 Encoder-Decoder 架构

经典 Seq2Seq 由两个 RNN 组成：

- **Encoder**：读取输入序列 $\{x_1, \dots, x_T\}$，最终隐藏状态 $c$（context vector）作为整个输入的"语义摘要"。
- **Decoder**：以 $c$ 为初始隐藏状态，逐步生成输出 $\{y_1, \dots, y_{T'}\}$。每步输入为前一时刻的真值（teacher forcing）或预测值。

**瓶颈问题**：所有输入信息被压缩进固定大小的 $c$，长序列下信息丢失严重，早期 token 被遗忘。

### 1.3 Bahdanau 注意力

Bahdanau et al. (2014) 提出在每步解码时**动态关注**编码器的不同位置，而非依赖单一 $c$：

1. 用编码器所有时间步的隐藏状态 $\{h_1, \dots, h_T\}$ 作为"记忆"。
2. 解码第 $t$ 步时，用前一隐藏状态 $s_{t-1}$ 与每个 $h_i$ 计算对齐分数 $e_{ti}$。
3. softmax 得到注意力权重 $\alpha_{ti}$。
4. 加权求和得到上下文 $c_t = \sum_i \alpha_{ti} h_i$。
5. 用 $[c_t; s_{t-1}]$ 预测 $y_t$。

### 1.4 Luong 注意力

Luong et al. (2015) 改进：

- 用**当前**隐藏状态 $s_t$（而非前一步 $s_{t-1}$）计算对齐。
- 提供多种打分方式：dot、general、concat。
- 将 $c_t$ 与 $s_t$ 拼接后经 `tanh` 投影再预测。

### 1.5 Teacher Forcing

训练时解码器每步输入用**真实**的前一 token 而非模型预测，让训练更稳定、收敛更快。但推理时无真值，需用上一步预测，存在"训练-推理偏差"。Scheduled Sampling 可缓解。

---

## 二、数学原理

### 2.1 Encoder

$$
h_t^{\text{enc}} = \text{LSTM}_{\text{enc}}(x_t, h_{t-1}^{\text{enc}})
$$

输出所有时间步隐藏状态 $H = \{h_1, \dots, h_T\}$。

### 2.2 Bahdanau 对齐与上下文

对齐分数（加性形式）：

$$
e_{ti} = v_a^\top \tanh(W_a s_{t-1} + U_a h_i)
$$

注意力权重：

$$
\alpha_{ti} = \frac{\exp(e_{ti})}{\sum_j \exp(e_{tj})}
$$

上下文向量：

$$
c_t = \sum_i \alpha_{ti} h_i
$$

### 2.3 Decoder

$$
s_t = \text{LSTM}_{\text{dec}}([y_{t-1}; c_t], s_{t-1})
$$

$$
p(y_t \mid y_{<t}, x) = \text{softmax}(W_o [s_t; c_t])
$$

### 2.4 Luong 打分函数

$$
\text{score}(s_t, h_i) = \begin{cases}
s_t^\top h_i & \text{dot} \\
s_t^\top W_a h_i & \text{general} \\
v_a^\top \tanh(W_a [s_t; h_i]) & \text{concat}
\end{cases}
$$

---

## 三、代码实现

完整代码见 `02-Seq2Seq与注意力.py`。关键片段：

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class BahdanauAttention(nn.Module):
    def __init__(self, hid_dim):
        super().__init__()
        self.W = nn.Linear(hid_dim, hid_dim, bias=False)  # 解码器隐藏
        self.U = nn.Linear(hid_dim, hid_dim, bias=False)  # 编码器隐藏
        self.v = nn.Linear(hid_dim, 1, bias=False)

    def forward(self, s_prev, enc_outputs):
        # s_prev: (B, H), enc_outputs: (B, T, H)
        # 计算对齐分数 e_{ti}
        score = self.v(torch.tanh(
            self.W(s_prev).unsqueeze(1) + self.U(enc_outputs)
        )).squeeze(-1)               # (B, T)
        alpha = F.softmax(score, dim=1)                  # (B, T)
        context = torch.bmm(alpha.unsqueeze(1), enc_outputs).squeeze(1)  # (B, H)
        return context, alpha


class Decoder(nn.Module):
    def __init__(self, vocab_size, emb_dim, hid_dim):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim)
        self.lstm = nn.LSTMCell(emb_dim + hid_dim, hid_dim)
        self.attn = BahdanauAttention(hid_dim)
        self.fc = nn.Linear(hid_dim + emb_dim, vocab_size)  # 简化版

    def forward(self, y_prev, s_prev, c_prev, enc_outputs):
        context, alpha = self.attn(s_prev, enc_outputs)
        emb = self.emb(y_prev)
        s_new, c_new = self.lstm(torch.cat([emb, context], dim=1), (s_prev, c_prev))
        logits = self.fc(torch.cat([s_new, emb], dim=1))
        return logits, s_new, c_new, alpha
```

**代码讲解**：
- `bmm` 用于批量矩阵乘法：`alpha (B,1,T) @ enc_outputs (B,T,H) -> (B,1,H)`。
- `LSTMCell` 一步步解码，便于在每步动态计算注意力。
- 训练时用 teacher forcing；推理时用 `argmax` 选 token 作为下一步输入。

---

## 四、可视化说明

```
Encoder-Decoder + 注意力：

  Encoder                      Decoder
  ───────                      ───────
  x_1 → h_1 ─┐                 y_0 = <sos>
  x_2 → h_2 ─┤                  ↓
  x_3 → h_3 ─┼─→ attention ─→ [attn] → y_1
  ...       │  ↑    ↑    ↑      ↓
  x_T → h_T ─┘  α_1  α_2  α_T  [attn] → y_2
                                       ↓
                                      ... → <eos>

  每步解码时，α_t 给出对每个输入 token 的"关注强度"
```

```
注意力权重可视化（示例：英→中翻译）：

  输入:  I  love  deep  learning
  y_1=我     [0.7, 0.1, 0.1, 0.1]   ← 关注 "I"
  y_2=爱     [0.1, 0.8, 0.1, 0.0]   ← 关注 "love"
  y_3=深度   [0.0, 0.1, 0.7, 0.2]   ← 关注 "deep"
  y_4=学习   [0.0, 0.0, 0.2, 0.8]   ← 关注 "learning"
```

```
Bahdanau vs Luong：

  Bahdanau: 用 s_{t-1} 计算对齐，再生成 s_t
            score = v^T tanh(W s_{t-1} + U h_i)

  Luong:    先生成 s_t，再用 s_t 计算对齐
            score = s_t^T h_i (dot) 或 s_t^T W h_i (general)
```

---

## 五、常见问题与陷阱

1. **Teacher Forcing 比例**：全程 100% teacher forcing 会让模型过分依赖真值。可用 Scheduled Sampling 逐步混入预测。
2. **`<sos>` / `<eos>` 设计**：必须为解码器定义起始与结束符号，否则无法控制生成长度。
3. **变长输入的 attention**：需 mask padding 位置（设 $e_{ti} = -\infty$ 再 softmax），否则会"关注"到 pad 上。
4. **注意力爆炸**：序列很长时 $\alpha$ 易均匀化，可用 multi-head 或 sparse attention 改善。
5. **解码器隐藏初始化**：常见做法是 `s_0 = tanh(W h_T^enc)` 或直接 `s_0 = h_T^enc`。
6. **beam search**：贪心解码易陷入次优；推理时用 beam search 提升质量（保留 top-k 候选）。

---

## 六、实践练习

1. **不带注意力的 Seq2Seq**（🟢入门）：实现一个纯 Encoder-Decoder 模型（无注意力），在合成"反转数字序列"任务上训练。
2. **Bahdanau 注意力实现**（🟡进阶）：完整实现带注意力的 Seq2Seq，在同样任务上对比有/无注意力的精度差异。
3. **注意力可视化**（🔴高级）：在合成"翻译"任务上训练模型，提取每步的 $\alpha$ 权重并用 matplotlib 绘制热力图（输入 token × 输出 token）。

---

## 七、小结

本节核心要点：
- Seq2Seq 由 Encoder 和 Decoder 组成，处理变长输入到变长输出的映射。
- 经典 Seq2Seq 的瓶颈是固定大小的上下文向量，长序列信息丢失。
- Bahdanau 注意力让解码器每步动态关注编码器不同位置，显著提升长序列性能。
- Teacher Forcing 加速训练，但需注意训练-推理偏差；推理可用 beam search。
- 注意力机制是 Transformer 的前身，理解它对后续学习 Transformer 至关重要。

---

## 八、扩展阅读

- 📄 **论文**：[Sequence to Sequence Learning (Sutskever et al., 2014)](https://arxiv.org/abs/1409.3215) - Seq2Seq 原始论文
- 📄 **论文**：[Neural Machine Translation by Jointly Learning to Align and Translate (Bahdanau et al., 2014)](https://arxiv.org/abs/1409.0473) - Bahdanau 注意力
- 📄 **论文**：[Effective Approaches to Attention-based Neural Machine Translation (Luong et al., 2015)](https://arxiv.org/abs/1508.04025) - Luong 注意力
- 📄 **论文**：[Attention Is All You Need (Vaswani et al., 2017)](https://arxiv.org/abs/1706.03762) - Transformer（自注意力）
- 📖 **博客**：[The Illustrated Transformer (Alammar)](https://jalammar.github.io/illustrated-transformer/) - 注意力机制图解
- 🔗 **教程**：[PyTorch Seq2Seq Tutorial (Ben Trevett)](https://github.com/bentrevett/pytorch-seq2seq) - 系列实践教程
