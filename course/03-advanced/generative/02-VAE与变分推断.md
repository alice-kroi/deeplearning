---
title: "VAE与变分推断"
module: "generative"
stage: "advanced"
difficulty: "高级"
duration: "2.5小时"
prerequisites: ["深度学习基础", "概率论基础", "KL散度"]
learning_objectives:
  - "理解变分自编码器（VAE）的概率建模思想"
  - "掌握 ELBO（证据下界）的推导与重参数化技巧"
  - "理解 VAE 与 AE 的区别及生成过程"
  - "在合成数据上从零实现并训练一个 VAE"
status: "未开始"
created_at: "2026-08-08"
---

# VAE与变分推断

> 难度：高级 | 时长：2.5小时 | 状态：未开始

## 学习目标

完成本课程后，你将能够：
1. 解释变分推断为何用简单分布近似后验，并推导 ELBO
2. 描述重参数化技巧（reparameterization trick）及其必要性
3. 区分自编码器（AE）与变分自编码器（VAE）的本质差异
4. 在合成 2D 数据上实现并训练 VAE，从隐空间采样生成新样本

## 前置知识

- 自编码器结构（编码器 + 解码器）
- 高斯分布、KL 散度
- 期望最大化（EM）思想

---

## 一、概念讲解

**变分自编码器（VAE, Variational Autoencoder）** 由 Kingma 等人于 2013 年提出，是一种**显式概率生成模型**。与普通自编码器不同，VAE 不把输入映射为确定的隐向量，而是映射为**一个分布**（通常为高斯），从分布采样再解码，从而能生成全新样本。

### 1.1 概率模型

VAE 假设数据由隐变量 $z$ 生成：

- **先验** $p(z)$：通常为标准正态 $\mathcal{N}(0, I)$
- **似然** $p_\theta(x|z)$：解码器，给定 $z$ 生成 $x$ 的分布
- **后验** $p(z|x)$：给定 $x$ 推断 $z$，通常无法解析求

**变分推断**：用一个参数化分布 $q_\phi(z|x)$（编码器）近似真实后验 $p(z|x)$。

### 1.2 ELBO（证据下界）

由于 $\log p(x)$ 难以直接优化，最大化其下界 ELBO：

$$
\log p(x) \geq \mathcal{L}_{\text{ELBO}} = \mathbb{E}_{q_\phi(z|x)}[\log p_\theta(x|z)] - D_{\text{KL}}(q_\phi(z|x) \| p(z))
$$

- 第一项**重建项**：让解码器尽可能还原 $x$
- 第二项**正则项**：让编码器输出的分布接近标准正态先验

### 1.3 重参数化技巧

直接从 $q_\phi(z|x) = \mathcal{N}(\mu, \sigma^2)$ 采样不可导，无法反传梯度。**重参数化**把采样改写为：

$$
z = \mu + \sigma \cdot \epsilon,\quad \epsilon \sim \mathcal{N}(0, I)
$$

梯度通过 $\mu, \sigma$ 流通，$\epsilon$ 作为外部噪声不参与求导。

### 1.4 VAE vs AE

| 维度 | AE | VAE |
|------|----|----|
| 隐空间 | 确定向量 | 分布（$\mu, \sigma$） |
| 损失 | 重建误差 | 重建 + KL |
| 生成 | 不能直接生成 | 从 $\mathcal{N}(0,I)$ 采样生成 |
| 隐空间 | 无结构 | 连续、平滑 |

VAE 的隐空间被 KL 项"挤压"到接近标准正态，因此从 $\mathcal{N}(0,I)$ 任意采样都能生成合理样本。

---

## 二、数学原理

**ELBO 推导**：

$$
\log p(x) = \log \int p(x, z) dz = \log \int \frac{p(x,z)}{q(z|x)} q(z|x) dz
$$

由 Jensen 不等式：

$$
\log p(x) \geq \int q(z|x) \log \frac{p(x,z)}{q(z|x)} dz = \mathcal{L}_{\text{ELBO}}
$$

展开：

$$
\mathcal{L}_{\text{ELBO}} = \mathbb{E}_{q}[\log p(x|z)] + \mathbb{E}_{q}\left[\log \frac{p(z)}{q(z|x)}\right] = \mathbb{E}_{q}[\log p(x|z)] - D_{\text{KL}}(q \| p)
$$

**KL 散度与 $\log p(x)$ 的关系**：

$$
\log p(x) = \mathcal{L}_{\text{ELBO}} + D_{\text{KL}}(q(z|x) \| p(z|x))
$$

最大化 ELBO 等价于最小化近似后验与真实后验的 KL 散度。

**高斯解析 KL**：当 $q = \mathcal{N}(\mu, \sigma^2)$，$p = \mathcal{N}(0, I)$，

$$
D_{\text{KL}} = -\frac{1}{2}\sum_{i=1}^d (1 + \log \sigma_i^2 - \mu_i^2 - \sigma_i^2)
$$

**重参数化**：

$$
z = \mu_\phi(x) + \sigma_\phi(x) \odot \epsilon,\quad \epsilon \sim \mathcal{N}(0, I)
$$

使 $\mathbb{E}_{q}[\log p(x|z)]$ 可用 Monte Carlo 估计且梯度可传到 $\phi$。

---

## 三、代码实现

完整代码见 `02-VAE与变分推断.py`。核心片段：

```python
import torch
import torch.nn as nn

class VAE(nn.Module):
    def __init__(self, data_dim, hidden, latent_dim):
        super().__init__()
        # 编码器：x -> (mu, logvar)
        self.encoder = nn.Sequential(
            nn.Linear(data_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
        )
        self.fc_mu = nn.Linear(hidden, latent_dim)
        self.fc_logvar = nn.Linear(hidden, latent_dim)
        # 解码器：z -> x
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, data_dim),
        )

    def encode(self, x):
        h = self.encoder(x)
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)  # sigma = exp(0.5*logvar)
        eps = torch.randn_like(std)
        return mu + std * eps  # 重参数化

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return self.decode(z), mu, logvar

# 损失函数
def vae_loss(recon_x, x, mu, logvar):
    # 重建项（MSE）
    recon = F.mse_loss(recon_x, x, reduction='sum')
    # KL 项（高斯解析解）
    kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return recon + kl, recon, kl
```

**代码讲解**：
- `fc_mu` / `fc_logvar`：分别输出高斯的均值与对数方差（用 logvar 保证 $\sigma^2 > 0$）
- `reparameterize`：把不可导的采样转化为可导运算
- 损失用 `sum` 而非 `mean`，与 KL 解析式保持量纲一致

---

## 四、可视化说明

```
VAE 结构：

       x ──> Encoder ──> mu, logvar
                          │
                z = mu + sigma * eps  （重参数化）
                          │
                    Decoder ──> x_recon

损失：
   L = ||x - x_recon||²  +  KL(N(mu,sigma²) || N(0,I))
       └── 重建项 ──┘     └── 让隐空间接近标准正态 ──┘

隐空间示意（2D）：
  AE 隐空间（无结构）：        VAE 隐空间（聚集到 N(0,I)）：
     ·  ·                          ·
        ·    ·                    ·   ·
        ·                          ·
   ·         ·                    ·     ·
       ·                          ·   ·
   （散乱，不可采样）            （聚集，任意点可生成合理样本）

生成新样本：
  z ~ N(0, I)  ──> Decoder ──> 新样本 x
```

---

## 五、常见问题与陷阱

1. **`logvar` 数值不稳**：$\sigma^2 = e^{\text{logvar}}$ 可能爆炸，可加 clamp 限制范围。
2. **KL 项与重建项不平衡**：KL 过强导致生成模糊，过弱导致隐空间不规整，可调 $\beta$（$\beta$-VAE）。
3. **未用重参数化**：直接 `z = torch.normal(mu, sigma)` 不可导，训练失败。
4. **`reduction` 不一致**：重建项与 KL 项都要 sum 或都要 mean，否则量纲不匹配。
5. **生成模糊**：MSE 重建天然偏向均值，导致模糊；可用离散似然（如交叉熵）或扩散模型改进。

---

## 六、实践练习

完成以下练习巩固所学内容：

1. **基础 VAE 训练**（🟢入门）：在合成 2D 双高斯数据上训练 VAE，从隐空间采样生成新样本。
2. **隐空间插值**（🟡进阶）：取两个真实样本编码为 $z_1, z_2$，在它们之间线性插值并解码，观察样本平滑过渡。
3. **$\beta$-VAE 实验**（🔴高级）：调节 KL 权重 $\beta$，观察隐空间解耦程度与重建质量的权衡。

---

## 七、小结

本节核心要点：
- VAE 用变分推断近似后验，是显式概率生成模型
- ELBO = 重建项 - KL 项，最大化 ELBO 等价于最大化似然下界
- 重参数化 $z = \mu + \sigma \epsilon$ 使采样可导
- KL 项把隐空间规整为标准正态，使任意采样都能生成合理样本

---

## 八、扩展阅读

- 📄 **论文**：[Auto-Encoding Variational Bayes (Kingma & Welling, 2013)](https://arxiv.org/abs/1312.6114) - VAE 原始论文
- 📄 **论文**：[β-VAE](https://arxiv.org/abs/1804.03599) - 解耦表示学习
- 📖 **博客**：[Tutorial on Variational Autoencoders (Doersch)](https://arxiv.org/abs/1606.05908) - VAE 入门教程
- ➡️ **下一节**：[扩散模型](./03-扩散模型.md)
