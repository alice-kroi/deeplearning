---
title: "经典CNN架构"
module: "cnn"
stage: "core"
difficulty: "进阶"
duration: "3小时"
prerequisites: ["卷积操作原理", "池化层", "PyTorch nn.Module"]
learning_objectives:
  - "理解 LeNet/VGG/ResNet 的设计思想与演进脉络"
  - "掌握残差连接（Residual Connection）的数学原理与作用"
  - "能够从零搭建 ResNet BasicBlock 并组装成完整网络"
  - "在合成数据上训练 ResNet 并对比有无残差连接的差异"
status: "未开始"
created_at: "2026-08-08"
---

# 经典CNN架构

> 难度：进阶 | 时长：3小时 | 状态：未开始

## 学习目标

完成本课程后，你将能够：
1. 描述 LeNet、VGG、ResNet 的关键创新与适用场景
2. 解释残差连接如何缓解深层网络的梯度消失与退化问题
3. 从零实现 ResNet 的 BasicBlock 与完整网络
4. 在合成数据上训练并对比有/无残差连接的训练效果

## 前置知识

- 卷积操作（kernel/stride/padding）
- 池化层与全局平均池化
- PyTorch `nn.Sequential`、`nn.Module`

---

## 一、概念讲解

### 1.1 LeNet-5（1998）

LeCun 提出的 LeNet-5 是 CNN 的开山之作，用于手写数字识别。结构：`Conv → Pool → Conv → Pool → FC → FC → Output`。核心思想：卷积提取局部特征 + 全连接分类。

### 1.2 AlexNet（2012）

在 ImageNet 上引爆深度学习。关键创新：ReLU 激活、Dropout、GPU 训练、数据增强、局部响应归一化。

### 1.3 VGG（2014）

牛津大学提出，核心思想是**用堆叠的 3×3 小核替代大核**：3 个 3×3 卷积感受野等于 1 个 7×7，但参数更少、非线性更强。VGG-16/VGG-19 是经典配置。

### 1.4 ResNet（2015）

何恺明等提出**残差连接（Residual Connection）**，解决深层网络"退化问题"——层数增加时训练误差反而上升（不是过拟合，而是优化困难）。

残差块结构：

$$
y = F(x, W) + x
$$

其中 $F(x, W)$ 是残差映射，$x$ 通过短路连接直接加到输出。网络只需学习"残差" $F(x) = y - x$，比直接学习 $y$ 更容易。

ResNet 可训练到 152 层甚至更深，是现代 CNN 的基础架构。

### 1.5 Inception 与 DenseNet（拓展）

- **Inception**：多尺度并行卷积（1×1, 3×3, 5×5 同时），1×1 卷积降维。
- **DenseNet**：每层都连接到前面所有层，特征复用。

---

## 二、数学原理

### 2.1 残差连接

设网络需要学习映射 $\mathcal{H}(x)$，残差块改为学习 $\mathcal{F}(x) = \mathcal{H}(x) - x$，则：

$$
\mathcal{H}(x) = \mathcal{F}(x) + x
$$

**梯度反向传播**：对 $x$ 求导：

$$
\frac{\partial \mathcal{H}}{\partial x} = \frac{\partial \mathcal{F}}{\partial x} + 1
$$

其中"+1"项让梯度可以无损地通过短路传到前面，缓解梯度消失。

### 2.2 退化问题

实验表明：直接堆叠到 56 层的普通网络在 ImageNet 上比 20 层训练误差更高，并非过拟合，而是优化困难。残差连接让深层网络至少可以"恒等映射"（$\mathcal{F}(x)=0$），保证不退化。

### 2.3 Bottleneck 结构

ResNet-50/101/152 使用 1×1 → 3×3 → 1×1 的 bottleneck：先用 1×1 降通道数（减少计算），3×3 卷积，再 1×1 升回。在保证感受野的同时大幅降低计算量。

---

## 三、代码实现

完整代码见 `02-经典CNN架构.py`。关键片段：

```python
import torch
import torch.nn as nn

class BasicBlock(nn.Module):
    """ResNet 的基础残差块（两层 3×3 卷积）"""
    expansion = 1

    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)

        # 若通道或分辨率变化，需用 1×1 卷积调整 shortcut
        self.shortcut = nn.Identity()
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = out + self.shortcut(x)   # 残差相加
        return self.relu(out)
```

**代码讲解**：
- `bn1/bn2` 在 conv 后、ReLU 前，是现代 CNN 标准做法。
- 当 `stride != 1` 或通道数变化时，shortcut 需用 1×1 卷积匹配维度。
- 残差相加必须在 ReLU 之前完成，否则短路会丢失非线性。

---

## 四、可视化说明

```
VGG-16 结构（简）：

  输入 224×224×3
    │
    ├─ [Conv3-64] ×2  →  Pool  →  112×112×64
    ├─ [Conv3-128]×2  →  Pool  →  56×56×128
    ├─ [Conv3-256]×3  →  Pool  →  28×28×256
    ├─ [Conv3-512]×3  →  Pool  →  14×14×512
    ├─ [Conv3-512]×3  →  Pool  →  7×7×512
    └─ FC-4096 → FC-4096 → FC-1000
```

```
ResNet BasicBlock：

      x ─────────────────────┐
      │                       │
   Conv3×3 → BN → ReLU        │ (shortcut)
      │                       │
   Conv3×3 → BN               │
      │                       │
      └─────── + ←────────────┘
                │
              ReLU
                │
                y
```

```
退化问题（示意）：

  error
   │\
   │ \    56-layer plain（训练误差反而高）
   │  \____
   │   ↘         
   │    ↘  20-layer plain
   │     ↘____________
   │      ↘  ResNet-56（最低）
   │       ↘____________
   └───────────────────→ depth
```

---

## 五、常见问题与陷阱

1. **shortcut 维度不匹配**：通道数变化或 stride>1 时必须用 1×1 卷积调整 shortcut，否则相加会报错。
2. **BN 与 ReLU 顺序**：标准是 Conv → BN → ReLU；残差相加在最后一个 BN 之后、最终 ReLU 之前。
3. **inplace=True**：在残差块中 ReLU 用 inplace 可能破坏梯度，需谨慎。
4. **第一层大核**：ResNet 第一层用 7×7 + maxpool，便于快速降采样；小数据集可改为 3×3。
5. **零初始化**：把残差分支最后 BN 的 gamma 初始化为 0，让初始时残差块等效于恒等映射，训练更稳。
6. **VGG 参数量巨大**：FC 层参数上亿，现代网络多用全局平均池化替代。

---

## 六、实践练习

1. **复现 LeNet**（🟢入门）：用 `nn.Sequential` 搭建 LeNet-5（Conv-Pool-Conv-Pool-FC-FC），在合成数据上前向并打印每层输出尺寸。
2. **实现 VGG-style block**（🟡进阶）：编写函数 `vgg_block(in_ch, out_ch, n_conv)` 返回 n 个 3×3 卷积 + 1 个 maxpool 的子模块，组装一个简化 VGG。
3. **残差 vs 平行对比**（🔴高级）：构造 10 层网络，分别用普通堆叠和残差块，在合成回归任务上训练并对比损失下降速度。

---

## 七、小结

本节核心要点：
- LeNet 奠定 CNN 范式，VGG 推广小核堆叠，ResNet 通过残差连接突破深度限制。
- 残差连接让梯度通过短路无损传播，缓解梯度消失与退化问题，使百层网络可训练。
- ResNet 的 BasicBlock 由两层 3×3 卷积 + BN + 短路组成；Bottleneck 用 1×1 降维减少计算。
- 现代网络多用全局平均池化替代大 FC，大幅减少参数量。

---

## 八、扩展阅读

- 📄 **论文**：[Deep Residual Learning for Image Recognition (He et al., 2015)](https://arxiv.org/abs/1512.03385) - ResNet
- 📄 **论文**：[Very Deep Convolutional Networks (Simonyan & Zisserman, 2014)](https://arxiv.org/abs/1409.1556) - VGG
- 📄 **论文**：[Going Deeper with Convolutions (Szegedy et al., 2014)](https://arxiv.org/abs/1409.4842) - Inception/GoogLeNet
- 📄 **论文**：[Densely Connected Convolutional Networks (Huang et al., 2016)](https://arxiv.org/abs/1608.06993) - DenseNet
- 🔗 **资源**：[torchvision.models](https://pytorch.org/vision/stable/models.html) - 预训练经典模型
- ➡️ **下一节**：[目标检测](./03-目标检测.md)
