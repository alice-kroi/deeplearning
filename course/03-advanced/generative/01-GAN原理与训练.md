---
title: "GAN原理与训练"
module: "generative"
stage: "advanced"
difficulty: "高级"
duration: "2.5小时"
prerequisites: ["深度学习基础", "损失函数与优化器", "PyTorch基础"]
learning_objectives:
  - "理解生成对抗网络的博弈思想与生成器/判别器角色"
  - "掌握 GAN 的 minmax 目标函数及其数学含义"
  - "理解 GAN 训练难点（模式崩溃、不收敛）及常见对策"
  - "在合成 2D 数据上从零实现并训练一个简单 GAN"
status: "未开始"
created_at: "2026-08-08"
---

# GAN原理与训练

> 难度：高级 | 时长：2.5小时 | 状态：未开始

## 学习目标

完成本课程后，你将能够：
1. 解释 GAN 中生成器与判别器的对抗博弈关系
2. 推导 GAN 的 minmax 目标函数与最优判别器形式
3. 列举 GAN 训练中的常见问题（模式崩溃、梯度消失）及缓解策略
4. 在合成 2D 数据上实现并训练一个 GAN，观察生成样本分布变化

## 前置知识

- 深度学习基础（MLP、反向传播）
- 交叉熵损失、二元分类
- Adam 优化器

---

## 一、概念讲解

**生成对抗网络（GAN, Generative Adversarial Network）** 由 Goodfellow 等人于 2014 年提出，是一种隐式生成模型。它通过两个网络的"博弈"学习数据分布：**生成器 G** 把噪声映射为样本，试图骗过判别器；**判别器 D** 试图区分真实样本与生成样本。当达到均衡时，G 生成的样本与真实分布难以区分。

### 1.1 生成器与判别器

- **生成器 G**：输入随机噪声 $z \sim p_z$，输出 $G(z)$，目标是让 $D(G(z)) \to 1$（被判为真）
- **判别器 D**：输入样本 $x$，输出 $D(x) \in [0,1]$ 表示"为真"的概率，目标是真样本输出 1、假样本输出 0

二者交替训练，互为对手。

### 1.2 博弈过程

```
真实样本 x ──> D ──> 真假概率
                ↑ 判别
噪声 z ──> G ──> 生成样本 G(z) ──> D

G 想让 D(G(z)) 越大越好（骗过 D）
D 想让 D(x) 大、D(G(z)) 小（识破 G）
```

### 1.3 训练难点

1. **模式崩溃（Mode Collapse）**：G 只生成少数几种样本，缺乏多样性
2. **不收敛**：G 与 D 互相追逐，难以稳定达到纳什均衡
3. **梯度消失**：D 太强时，G 的梯度趋零学不动
4. **评估困难**：没有显式似然，需用 FID/IS 等指标

### 1.4 改进方向

- **DCGAN**：用卷积替换 MLP，更稳定
- **WGAN**：用 Wasserstein 距离替代 JS 散度，缓解梯度消失
- **SN-GAN**：谱归一化稳定 D
- **StyleGAN**：分层控制风格，质量极高

---

## 二、数学原理

**GAN 目标函数（minmax）**：

$$
\min_G \max_D V(D, G) = \mathbb{E}_{x \sim p_{\text{data}}(x)}[\log D(x)] + \mathbb{E}_{z \sim p_z(z)}[\log(1 - D(G(z)))]
$$

**最优判别器**：固定 G 时，最优 D 为

$$
D^*(x) = \frac{p_{\text{data}}(x)}{p_{\text{data}}(x) + p_g(x)}
$$

**全局最优**：当 $p_g = p_{\text{data}}$ 时，$D^*(x) = 1/2$，此时目标函数值为 $-\log 4$。

**实际训练技巧**：直接最小化 $\log(1-D(G(z)))$ 在 D 强时梯度消失，常用**非饱和损失**：

$$
\mathcal{L}_G = -\mathbb{E}_{z}[\log D(G(z))]
$$

即让 G 最大化"被判为真"的概率，梯度更友好。

**二元交叉熵形式**：

- D 对真样本：$\mathcal{L}_{\text{real}} = -\log D(x)$
- D 对假样本：$\mathcal{L}_{\text{fake}} = -\log(1 - D(G(z)))$
- G 的损失：$\mathcal{L}_G = -\log D(G(z))$

---

## 三、代码实现

完整代码见 `01-GAN原理与训练.py`。核心片段：

```python
import torch
import torch.nn as nn

# 生成器：噪声 -> 样本
class Generator(nn.Module):
    def __init__(self, noise_dim, data_dim, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(noise_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, data_dim),
        )

    def forward(self, z):
        return self.net(z)

# 判别器：样本 -> [0,1]
class Discriminator(nn.Module):
    def __init__(self, data_dim, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(data_dim, hidden),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden, hidden),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.net(x)

# 训练循环（关键步骤）
def train_step(real_data, G, D, opt_G, opt_D, noise_dim):
    B = real_data.size(0)
    real_label = torch.ones(B, 1)
    fake_label = torch.zeros(B, 1)

    # --- 训练 D ---
    z = torch.randn(B, noise_dim)
    fake = G(z).detach()
    d_loss = (bce(D(real_data), real_label) + bce(D(fake), fake_label)) / 2
    opt_D.zero_grad(); d_loss.backward(); opt_D.step()

    # --- 训练 G ---
    z = torch.randn(B, noise_dim)
    g_loss = bce(D(G(z)), real_label)  # 非饱和损失
    opt_G.zero_grad(); g_loss.backward(); opt_G.step()
    return d_loss, g_loss
```

**代码讲解**：
- `detach()`：训练 D 时切断 G 的梯度，只更新 D
- 非饱和损失：G 的目标让 D 把假样本判为真（label=1）
- `LeakyReLU`：D 中常用，避免负区梯度死掉

---

## 四、可视化说明

```
GAN 训练流程（2D 数据示例）：

真实数据分布（双月牙）：
     ●●●
   ●    ●
  ●      ●
  ●      ●
   ●    ●
     ●●●

初始生成样本（散乱）：
   ·     ·
     · ·
   ·     ·

训练后生成样本（应聚集到月牙）：
     ●●●
   ●    ●
  ●      ●
  ●      ●
   ●    ●
     ●●●

博弈过程：
  D 强 -> G 学得快
  G 强 -> D 难分辨
  均衡 -> D 输出 0.5，G 逼近真实分布
```

---

## 五、常见问题与陷阱

1. **D 太强导致 G 梯度消失**：可降低 D 学习率或减少 D 训练次数，或用 WGAN。
2. **模式崩溃**：G 只生成单一模式。可用 minibatch discrimination、unrolled GAN、特征匹配。
3. **G 和 D 都用 Sigmoid 输出**：只有 D 最后一层用 Sigmoid，G 输出层不接激活（或用 tanh 归一化到数据范围）。
4. **忘记 detach**：训练 D 时若不 detach，梯度会回传到 G，导致错误更新。
5. **标签平滑**：把真标签设为 0.9 而非 1.0 可稳定训练。

---

## 六、实践练习

完成以下练习巩固所学内容：

1. **训练基础 GAN**（🟢入门）：在合成 2D 双高斯数据上训练 GAN，绘制生成样本分布。
2. **模式崩溃复现**（🟡进阶）：故意降低 G 容量或减少噪声维度，观察模式崩溃现象并解释。
3. **WGAN 替换**（🔴高级）：把 BCE 损失替换为 Wasserstein 距离（D 不用 Sigmoid，加梯度惩罚），对比训练稳定性。

---

## 七、小结

本节核心要点：
- GAN 通过生成器与判别器对抗博弈学习数据分布
- minmax 目标在 $p_g = p_{\text{data}}$ 时达到均衡，D 输出 1/2
- 非饱和损失 $\mathcal{L}_G = -\log D(G(z))$ 缓解梯度消失
- 训练不稳定是 GAN 主要难点，需平衡 G/D 强度

---

## 八、扩展阅读

- 📄 **论文**：[Generative Adversarial Nets (Goodfellow et al., 2014)](https://arxiv.org/abs/1406.2661) - GAN 原始论文
- 📄 **论文**：[Wasserstein GAN](https://arxiv.org/abs/1701.07875) - WGAN 与训练稳定性
- 📄 **论文**：[DCGAN](https://arxiv.org/abs/1511.06434) - 卷积 GAN
- ➡️ **下一节**：[VAE与变分推断](./02-VAE与变分推断.md)
