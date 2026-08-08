---
title: "LSTM与GRU"
module: "rnn"
stage: "core"
difficulty: "进阶"
duration: "2.5小时"
prerequisites: ["神经网络基础", "反向传播", "PyTorch基础"]
learning_objectives:
  - "理解 RNN 的结构及其梯度消失/爆炸问题"
  - "掌握 LSTM 的三门（遗忘/输入/输出）与细胞状态机制"
  - "理解 GRU 的简化设计与重置/更新门"
  - "能够使用 nn.LSTM/nn.GRU 在合成数据上做序列分类"
status: "未开始"
created_at: "2026-08-08"
---

# LSTM与GRU

> 难度：进阶 | 时长：2.5小时 | 状态：未开始

## 学习目标

完成本课程后，你将能够：
1. 描述普通 RNN 的循环结构及其在长序列上的梯度消失问题
2. 解释 LSTM 中遗忘门、输入门、输出门的作用与细胞状态的传递
3. 对比 LSTM 与 GRU 的结构差异、参数量与适用场景
4. 使用 `nn.LSTM` / `nn.GRU` 完成合成数据的序列分类任务

## 前置知识

- 神经网络前向/反向传播
- 链式求导法则
- PyTorch `nn.Module`

---

## 一、概念讲解

### 1.1 RNN 基础

**循环神经网络（RNN）** 处理序列数据，每个时间步共享参数。设输入序列 $\{x_1, x_2, \dots, x_T\}$，隐藏状态 $h_t$ 依赖前一步：

$$
h_t = \tanh(W_{xh} x_t + W_{hh} h_{t-1} + b)
$$

RNN 优势：参数共享、可变长输入。但**长依赖问题**严重：反向传播时梯度连乘 $\frac{\partial h_t}{\partial h_{t-1}}$，长序列下趋于 0（消失）或 ∞（爆炸）。

### 1.2 LSTM

**长短期记忆网络（LSTM）** 由 Hochreiter & Schmidhuber (1997) 提出，通过**细胞状态 $c_t$** 和**三个门**控制信息流：

- **遗忘门 $f_t$**：决定丢弃多少旧细胞状态。
- **输入门 $i_t$**：决定写入多少新信息。
- **输出门 $o_t$**：决定输出多少细胞状态作为隐藏状态。

LSTM 让梯度有"直线通路"（$c_t = f_t \cdot c_{t-1} + i_t \cdot \tilde{c}_t$），缓解梯度消失。

### 1.3 GRU

**门控循环单元（GRU）** 由 Cho et al. (2014) 提出，是 LSTM 的简化版：

- **重置门 $r_t$**：控制前一隐藏状态如何参与候选。
- **更新门 $z_t$**：合并 LSTM 的遗忘门和输入门，决定保留多少旧信息。

GRU 参数比 LSTM 少 1/3，训练更快，在很多任务上精度相当。

### 1.4 双向 RNN

普通 RNN/LSTM 只用过去信息，双向版本同时从左到右和从右到左处理，输出拼接。常用于离线任务（如文本分类、命名实体识别）。

---

## 二、数学原理

### 2.1 LSTM 前向

$$
f_t = \sigma(W_f [h_{t-1}, x_t] + b_f) \quad \text{（遗忘门）}
$$

$$
i_t = \sigma(W_i [h_{t-1}, x_t] + b_i) \quad \text{（输入门）}
$$

$$
\tilde{c}_t = \tanh(W_c [h_{t-1}, x_t] + b_c) \quad \text{（候选细胞）}
$$

$$
c_t = f_t \odot c_{t-1} + i_t \odot \tilde{c}_t \quad \text{（细胞状态）}
$$

$$
o_t = \sigma(W_o [h_{t-1}, x_t] + b_o) \quad \text{（输出门）}
$$

$$
h_t = o_t \odot \tanh(c_t) \quad \text{（隐藏状态）}
$$

其中 $\sigma$ 是 sigmoid，$\odot$ 是按元素相乘。

### 2.2 GRU 前向

$$
z_t = \sigma(W_z [h_{t-1}, x_t] + b_z) \quad \text{（更新门）}
$$

$$
r_t = \sigma(W_r [h_{t-1}, x_t] + b_r) \quad \text{（重置门）}
$$

$$
\tilde{h}_t = \tanh(W [r_t \odot h_{t-1}, x_t] + b) \quad \text{（候选隐藏）}
$$

$$
h_t = (1 - z_t) \odot h_{t-1} + z_t \odot \tilde{h}_t \quad \text{（隐藏状态）}
$$

GRU 用一个更新门同时控制"遗忘"和"输入"（互为 1−关系），且没有独立的细胞状态。

### 2.3 梯度通路

LSTM 中 $\frac{\partial c_t}{\partial c_{t-1}} = f_t$，若 $f_t \approx 1$，则梯度可无损传回，缓解消失。RNN 中 $\frac{\partial h_t}{\partial h_{t-1}}$ 含 $\tanh'$ 与权重矩阵乘法，连乘易消失。

---

## 三、代码实现

完整代码见 `01-LSTM与GRU.py`。关键片段：

```python
import torch
import torch.nn as nn

# 单层 LSTM
lstm = nn.LSTM(input_size=10, hidden_size=20, num_layers=1, batch_first=True)
x = torch.randn(4, 8, 10)          # (batch, seq_len, input_size)
output, (h_n, c_n) = lstm(x)
print(output.shape)                 # (4, 8, 20)
print(h_n.shape, c_n.shape)         # (1, 4, 20) (1, 4, 20)

# 序列分类任务：取最后时刻输出做分类
class SeqClassifier(nn.Module):
    def __init__(self, in_dim, hid, num_classes):
        super().__init__()
        self.lstm = nn.LSTM(in_dim, hid, batch_first=True)
        self.fc = nn.Linear(hid, num_classes)

    def forward(self, x):
        out, (h_n, _) = self.lstm(x)
        return self.fc(h_n[-1])     # 用最后一层最后时刻隐藏状态
```

**代码讲解**：
- `batch_first=True` 让输入形状为 `(batch, seq, feature)`，更直观。
- `output` 包含所有时间步的隐藏状态；`h_n` 是最后一层每个方向最后时刻的隐藏状态。
- 序列分类常用 `h_n[-1]` 或 `output[:, -1]` 作为分类头输入。

---

## 四、可视化说明

```
RNN 展开图：

  x_1    x_2    x_3   ...   x_T
   ↓      ↓      ↓            ↓
  [RNN]→[RNN]→[RNN]→ ... →[RNN]
   │      │      │            │
   h_1    h_2    h_3          h_T

  参数 W_xh, W_hh 在所有时间步共享
```

```
LSTM 单元内部：

         c_{t-1} ───× f_t ─── + ───× o_t ─── c_t
                          ↑          │
                         i_t        tanh
                          ↑          │
                         ~c_t       h_t
                          ↑
        [h_{t-1}, x_t] → 4 个线性层 → f, i, ~c, o
```

```
GRU 单元内部：

         h_{t-1} ──× (1-z_t) ── + ─── h_t
                       ↑          ↑
                      z_t        z_t * ~h_t
                                 ↑
                                ~h_t  (用 r_t 调制 h_{t-1})
```

```
参数量对比（hidden=H, input=I）：

  RNN:   3*(H*I + H*H + H)         = 基准
  LSTM:  4*(H*I + H*H + H)         = 4× RNN
  GRU:   3*(H*I + H*H + H)         = 3× RNN（比 LSTM 少 1/4）
```

---

## 五、常见问题与陷阱

1. **hidden 初始化**：默认为 0，某些任务用正交初始化或可学习初始隐藏状态效果更好。
2. **梯度裁剪**：RNN/LSTM 仍可能梯度爆炸，常用 `torch.nn.utils.clip_grad_norm_`。
3. **batch_first**：默认 `False` 时形状为 `(seq, batch, feature)`，与多数数据加载习惯不符，建议设 `True`。
4. **变长序列**：长batch 中短序列需 padding，配合 `pack_padded_sequence` / `pad_packed_sequence` 避免浪费计算。
5. **num_layers 多层堆叠**：层数过多易过拟合且训练慢，常用 2~3 层。
6. **dropout 位置**：`nn.LSTM` 的 `dropout` 参数仅在多层间生效，最后一层之后需手动加。
7. **GRU vs LSTM 选择**：数据少优先 GRU（参数少），追求精度优先 LSTM。

---

## 六、实践练习

1. **手动 LSTM 单元**（🟢入门）：用 `nn.Linear` 实现一个时间步的 LSTM 计算，验证与 `nn.LSTMCell` 输出一致。
2. **序列分类对比**（🟡进阶）：在合成序列数据上对比 RNN、LSTM、GRU 的训练损失与精度。
3. **长依赖任务**（🔴高级）：构造一个需要长距离依赖的合成任务（如"序列第 1 个元素决定标签"），对比 RNN 和 LSTM 在不同序列长度下的表现。

---

## 七、小结

本节核心要点：
- RNN 通过参数共享处理序列，但长序列下梯度消失/爆炸严重。
- LSTM 引入细胞状态和三个门，让梯度有"直线通路"，缓解长依赖问题。
- GRU 简化 LSTM 为两个门，参数更少、训练更快，性能常常相当。
- PyTorch 中 `nn.LSTM/nn.GRU` 接口统一，注意 `batch_first`、`pack_padded_sequence`、梯度裁剪等工程细节。

---

## 八、扩展阅读

- 📄 **论文**：[Long Short-Term Memory (Hochreiter & Schmidhuber, 1997)](https://www.bioinf.jku.at/publications/older/2604.pdf) - LSTM 原始论文
- 📄 **论文**：[Learning Phrase Representations using RNN Encoder-Decoder (Cho et al., 2014)](https://arxiv.org/abs/1406.1078) - GRU
- 📄 **论文**：[LSTM: A Search Space Odyssey (Greff et al., 2017)](https://arxiv.org/abs/1503.04069) - LSTM 各变体对比
- 📖 **书籍**：《深度学习》（Goodfellow）第10章 - 序列建模
- 📖 **博客**：[Understanding LSTM Networks (Olah, 2015)](https://colah.github.io/posts/2015-08-Understanding-LSTMs/) - 经典图解
- ➡️ **下一节**：[Seq2Seq与注意力](./02-Seq2Seq与注意力.md)
