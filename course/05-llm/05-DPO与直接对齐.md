---
title: "DPO与直接对齐"
module: "llm"
stage: "advanced"
difficulty: "专家"
duration: "3小时"
prerequisites: ["对齐技术RLHF", "Bradley-Terry模型", "KL散度", "SFT损失", "强化学习目标函数"]
learning_objectives:
  - "理解DPO动机：避免RL的不稳定性与显式奖励模型的在线推理开销"
  - "完整推导DPO：从RLHF的KL约束目标 → 最优策略闭式解 → Bradley-Terry → DPO分类损失"
  - "掌握DPO损失的sigmoid形式、β参数作用、参考模型的角色与隐式奖励"
  - "对比DPO变体：KTO(非成对)、IPO(等周约束)、SimPO(无参考/长度归一)、ORPO(无参考/SFT融合)"
  - "掌握DPO的工程实现细节：β选择、数据格式、数值稳定性、reference-free方案"
status: "未开始"
created_at: "2026-08-08"
---

# DPO与直接对齐

> 难度：专家 | 时长：3小时 | 状态：未开始

## 学习目标

完成本课程后，你将能够：

1. 解释 DPO 为何能在不训练显式 RM、不做在线采样的情况下等价于 RLHF；
2. 完整推导 DPO 损失的四个步骤，并说明每步的数学依据；
3. 实现 DPO 损失与参考模型 logprob 计算，处理 β 选择与数值稳定性；
4. 对比 KTO、IPO、SimPO、ORPO 的损失形式与适用场景；
5. 识别 DPO 的实践陷阱（过度优化、长度偏置、参考模型依赖）并给出对策。

## 前置知识

- 对齐技术 RLHF 与 PPO（见 `04-对齐技术RLHF.md`）
- Bradley-Terry 模型与 pairwise loss
- KL 散度与变分优化
- SFT 损失与自回归生成

---

## 一、概念讲解

### 1.1 DPO 的动机

RLHF-PPO 虽强大但工程复杂：
- **四模型同显存**（actor/critic/reward/reference），显存与算力开销约 4× SFT；
- **在线采样**：每步要用 actor 生成回答，生成是 autoregressive 的慢过程；
- **超参敏感**：KL 系数、PPO clip、GAE λ、value loss 权重等需精细调；
- **训练不稳定**：reward hacking、value 估计噪声、分布漂移。

**DPO（Direct Preference Optimization, Rafailov et al. 2023）** 的核心洞察：**RLHF 的最优策略与奖励函数之间存在闭式关系**，可把"求最优策略"重参数化为"用策略表达奖励"，从而把 RLHF 的 RL 问题转化为**监督分类问题**——直接用偏好数据训练策略，无需显式 RM、无需在线采样、无需 critic。

DPO 的优势：
- **简单**：只需 actor + reference 两模型（reference 冻结只前向），无 critic、无在线采样；
- **稳定**：是标准监督学习，无 PPO 的不稳定性；
- **高效**：训练成本接近 SFT，远低于 PPO；
- **理论等价**：在 Bradley-Terry 假设下与 RLHF 等价。

### 1.2 DPO 推导链条（核心）

DPO 的推导是四步重参数化，是本节重点：

**第一步：RLHF 的 KL 约束目标**

$$
\max_\theta \mathbb{E}_{x, y \sim \pi_\theta}[r_\phi(x,y)] - \beta \, \mathbb{E}_x [D_{\text{KL}}(\pi_\theta(\cdot|x) \| \pi_{\text{ref}}(\cdot|x))]
$$

**第二步：求解最优策略的闭式解**

把目标写成变分优化，对每个 $(x, y)$ 求 $\pi^*$。用 Lagrangian 求解（带归一化约束 $\sum_y \pi(y|x) = 1$），得：

$$
\pi^*(y|x) = \frac{1}{Z(x)} \pi_{\text{ref}}(y|x) \exp\left( \frac{1}{\beta} r_\phi(x, y) \right)
$$

其中 $Z(x) = \sum_y \pi_{\text{ref}}(y|x) \exp(r_\phi(x,y)/\beta)$ 是配分函数。

**关键反转**：从上式反解奖励：

$$
r_\phi(x, y) = \beta \log \frac{\pi^*(y|x)}{\pi_{\text{ref}}(y|x)} + \beta \log Z(x)
$$

即"奖励 = β × (策略与参考的对数比) + β × log Z"。

**第三步：代入 Bradley-Terry**

Bradley-Terry 偏好模型：

$$
P(y_w \succ y_l | x) = \sigma(r_\phi(x, y_w) - r_\phi(x, y_l))
$$

把第二步的奖励代入：

$$
r(x, y_w) - r(x, y_l) = \beta \log \frac{\pi^*(y_w|x)}{\pi_{\text{ref}}(y_w|x)} - \beta \log \frac{\pi^*(y_l|x)}{\pi_{\text{ref}}(y_l|x)}
$$

**注意 $\log Z(x)$ 项相消了**——这是 DPO 能去 RM 的关键！

**第四步：得到 DPO 损失**

把最优策略 $\pi^*$ 替换为可学习的 $\pi_\theta$，最大似然偏好数据：

$$
\mathcal{L}_{\text{DPO}}(\theta) = -\mathbb{E}_{(x, y_w, y_l)} \left[ \log \sigma\left( \beta \log \frac{\pi_\theta(y_w|x)}{\pi_{\text{ref}}(y_w|x)} - \beta \log \frac{\pi_\theta(y_l|x)}{\pi_{\text{ref}}(y_l|x)} \right) \right]
$$

这就是 DPO 损失——一个**带 sigmoid 的二分类损失**，输入是"策略与参考的对数比之差"，仅靠偏好对 $(y_w, y_l)$ 监督，无需显式 RM。

### 1.3 DPO 损失的直观理解

把 $\hat{r}_\theta(x, y) = \beta \log \frac{\pi_\theta(y|x)}{\pi_{\text{ref}}(y|x)}$ 称为**隐式奖励**（implicit reward）。DPO 损失即：

$$
\mathcal{L}_{\text{DPO}} = -\log \sigma(\hat{r}_\theta(x, y_w) - \hat{r}_\theta(x, y_l))
$$

形式上与 RM 的 pairwise loss 完全一致，只是"奖励"由策略与参考的对数比表达。直观：**让策略在偏好回答 $y_w$ 上的概率相对参考提升，在 $y_l$ 上相对参考下降**。

**β 的作用**：
- β 小：对 KL 不敏感，策略可大幅偏离参考（类似低 KL 惩罚，激进对齐，易过度优化）；
- β 大：强约束在参考附近（类似高 KL 惩罚，保守，对齐弱）。
- 典型 β ∈ [0.1, 0.5]，β=0.1 较激进，β=0.5 较稳。

**参考模型 $\pi_{\text{ref}}$ 的角色**：
- 提供基线，DPO 学的是"相对参考的偏移"；
- 通常是 SFT 模型（已学会指令格式）；
- 必须冻结，否则 $\hat{r}_\theta$ 无意义。

### 1.4 DPO 与 RLHF 的理论关系

DPO 推导证明：在 Bradley-Terry 假设下，**DPO 的最优解等价于 RLHF 的最优解**（同一个 $\pi^*$）。但实践中有差异：
- DPO 是离线监督学习，不探索（无在线采样），无法发现 RM 训练集外的新偏好；
- RLHF-PPO 在线采样能探索，但需更复杂工程；
- DPO 对偏好数据分布敏感（分布外泛化弱于 RLHF）。

**隐式奖励的可提取性**：DPO 训练后，$\hat{r}_\theta(x, y) = \beta \log \frac{\pi_\theta(y|x)}{\pi_{\text{ref}}(y|x)}$ 就是隐式学到的奖励函数，可用于分析、评估或迁移。Rafailov et al. (2024) 证明 DPO 学到的隐式奖励与显式 RM 高度相关。

### 1.5 DPO 变体对比

DPO 的简洁催生了一系列变体，针对其缺陷（成对数据需求、长度偏置、参考模型开销、SFT-DPO 分离）改进：

**（1）KTO（Kahneman-Tversky Optimization, Ethayarajh et al. 2024）**

动机：偏好数据难采集，二元反馈（👍/👎）更易获取。KTO 用**非成对**二元反馈，借鉴前景理论（人对损失的厌恶大于收益）：

$$
\mathcal{L}_{\text{KTO}} = \mathbb{E}_{y_w \sim D_w}[\sigma(\beta \hat{r}_\theta - z_{\text{ref}})] + \lambda \mathbb{E}_{y_l \sim D_l}[\sigma(z_{\text{ref}} - \beta \hat{r}_\theta)]
$$

其中 $z_{\text{ref}}$ 是参考的隐式奖励分位数，$\lambda > 1$ 反映损失厌恶。KTO 只需"好/坏"标签，不需成对，数据效率高。

**（2）IPO（Identity Preference Optimization, Azar et al. 2023）**

动机：DPO 在偏好确定性高（人类标注高度一致）时过拟合（softmax 把 logit 差推到很大）。IPO 用等周（isotonic）约束替代 sigmoid：

$$
\mathcal{L}_{\text{IPO}} = \left( \hat{r}_\theta(x, y_w) - \hat{r}_\theta(x, y_l) - \frac{1}{2\beta} \right)^2
$$

即让"隐式奖励差"接近 $1/(2\beta)$（一个常数），而非无限大。IPO 更稳健，不易过拟合。

**（3）SimPO（Simple Preference Optimization, Meng et al. 2024）**

动机：参考模型 $\pi_{\text{ref}}$ 需额外显存与计算。SimPO 去掉参考模型，用**序列平均 logprob** 作为隐式奖励，并加长度归一与 margin：

$$
\hat{r}_{\text{SimPO}}(x, y) = \frac{\beta}{|y|} \log \pi_\theta(y|x) = \frac{\beta}{|y|} \sum_t \log \pi_\theta(y_t | x, y_{<t})
$$

$$
\mathcal{L}_{\text{SimPO}} = -\log \sigma\left( \frac{\beta}{|y_w|} \log \pi_\theta(y_w|x) - \frac{\beta}{|y_l|} \log \pi_\theta(y_l|x) - \gamma \right)
$$

其中 $\gamma > 0$ 是 margin（保证偏好回答的概率比负样本高一个阈值），长度归一 $1/|y|$ 抑制长度偏置。SimPO 省显存、效果常优于 DPO。

**（4）ORPO（Odds Ratio Preference Optimization, Hong et al. 2024）**

动机：DPO 是"SFT 后再做偏好优化"两阶段，ORPO 把 SFT 与偏好优化融合为单阶段，无需参考模型。在 SFT 的 NLL 损失上加"胜负面 odds ratio 惩罚"：

$$
\mathcal{L}_{\text{ORPO}} = \mathcal{L}_{\text{SFT}}(y_w) + \lambda \cdot \text{LogOddsRatio}(y_w, y_l)
$$

其中 odds ratio $\frac{\text{odds}(y_w)}{\text{odds}(y_w) + \text{odds}(y_l)}$ 反映偏好回答的相对优势。ORPO 单阶段、无参考、省算力。

### 1.6 变体损失对比表

| 方法 | 数据形式 | 参考模型 | 损失核心 | 主要优势 |
|------|---------|---------|---------|---------|
| **DPO** | 成对 $(y_w, y_l)$ | 需要 | $-\log\sigma(\beta \log\frac{\pi_\theta(y_w)}{\pi_{\text{ref}}(y_w)} - \beta \log\frac{\pi_\theta(y_l)}{\pi_{\text{ref}}(y_l)})$ | 理论清晰，等价 RLHF |
| **KTO** | 非成对（好/坏标签）| 需要 | 前景理论 + 二元反馈 | 数据易采，损失厌恶建模 |
| **IPO** | 成对 | 需要 | $(\hat{r}_w - \hat{r}_l - 1/(2\beta))^2$ | 抗过拟合，等周约束 |
| **SimPO** | 成对 | **无需** | $-\log\sigma(\frac{\beta}{|y_w|}\log\pi(y_w) - \frac{\beta}{|y_l|}\log\pi(y_l) - \gamma)$ | 无参考、长度归一、省显存 |
| **ORPO** | 成对 | **无需** | $\mathcal{L}_{\text{SFT}}(y_w) + \lambda \text{LogOddsRatio}$ | 单阶段 SFT+偏好融合 |

### 1.7 工程实现细节

**β 选择**：β 控制对齐激进程度。β 太小（如 0.01）→ 策略偏离参考，过度优化、质量崩；β 太大（如 1.0）→ 对齐弱。实践中 β=0.1 是常用起点，根据 reward margin（$\hat{r}_w - \hat{r}_l$）动态调整。

**数据格式**：DPO 数据 $(x, y_w, y_l)$，需把 $x + y_w$ 与 $x + y_l$ 分别拼成两个序列，用参考模型与当前模型各算一次 logprob。注意 prompt 部分的 logprob 不计入（只在 response 部分算）。

**数值稳定性**：
- logprob 计算用 `log_softmax` 而非 `log(softmax)`，避免下溢；
- ratio $\log\frac{\pi_\theta}{\pi_{\text{ref}}}$ 用 logprob 差，避免数值问题；
- 长序列下 logprob 累积，注意 clamp 极端值。

**Reference-free（SimPO/ORPO）**：去掉参考模型可省一半显存，但失去"相对基线"约束，需靠长度归一或 margin 防止策略退化。SimPO 的 margin $\gamma$ 与 ORPO 的 $\lambda$ 是关键超参。

**与 SFT 联合**：DPO 容易"遗忘"SFT 能力（只看偏好对，不看正确性）。常在 DPO loss 加 $\alpha \mathcal{L}_{\text{SFT}}(y_w)$，即在偏好回答上额外做 SFT，保留能力。ORPO 天然融合 SFT。

---

## 二、数学原理

### 2.1 RLHF 目标的最优策略闭式解（详细推导）

RLHF 目标（对每个 $x$）：

$$
\max_{\pi} \mathbb{E}_{y \sim \pi(\cdot|x)}[r(x,y)] - \beta D_{\text{KL}}(\pi(\cdot|x) \| \pi_{\text{ref}}(\cdot|x))
$$

展开 KL：

$$
= \max_\pi \sum_y \pi(y|x) r(x,y) - \beta \sum_y \pi(y|x) \log \frac{\pi(y|x)}{\pi_{\text{ref}}(y|x)}
$$

约束 $\sum_y \pi(y|x) = 1$。构造 Lagrangian：

$$
\mathcal{L} = \sum_y \pi_y r_y - \beta \sum_y \pi_y (\log \pi_y - \log \pi_{\text{ref},y}) + \lambda \left( \sum_y \pi_y - 1 \right)
$$

对 $\pi_y$ 求导令其为 0：

$$
\frac{\partial \mathcal{L}}{\partial \pi_y} = r_y - \beta(\log \pi_y + 1 - \log \pi_{\text{ref},y}) + \lambda = 0
$$

解得：

$$
\log \pi_y^* = \frac{r_y}{\beta} + \log \pi_{\text{ref},y} - 1 + \frac{\lambda}{\beta}
$$

$$
\pi_y^* = \pi_{\text{ref},y} \exp\left(\frac{r_y}{\beta}\right) \cdot \exp\left(\frac{\lambda}{\beta} - 1\right)
$$

由 $\sum_y \pi_y^* = 1$ 确定 $\exp(\lambda/\beta - 1) = 1/Z(x)$，其中：

$$
Z(x) = \sum_y \pi_{\text{ref}}(y|x) \exp\left(\frac{r(x,y)}{\beta}\right)
$$

最终：

$$
\boxed{\pi^*(y|x) = \frac{1}{Z(x)} \pi_{\text{ref}}(y|x) \exp\left(\frac{r(x,y)}{\beta}\right)}
$$

### 2.2 奖励的反参数化

从闭式解反解 $r(x,y)$：

$$
\log \pi^*(y|x) = -\log Z(x) + \log \pi_{\text{ref}}(y|x) + \frac{r(x,y)}{\beta}
$$

$$
r(x,y) = \beta \log \frac{\pi^*(y|x)}{\pi_{\text{ref}}(y|x)} + \beta \log Z(x)
$$

### 2.3 代入 Bradley-Terry 与 $\log Z$ 消去

偏好概率：

$$
P(y_w \succ y_l | x) = \sigma(r(x, y_w) - r(x, y_l))
$$

代入反参数化奖励：

$$
r(x, y_w) - r(x, y_l) = \beta \log \frac{\pi^*(y_w|x)}{\pi_{\text{ref}}(y_w|x)} - \beta \log \frac{\pi^*(y_l|x)}{\pi_{\text{ref}}(y_l|x)} + \underbrace{\beta \log Z(x) - \beta \log Z(x)}_{=0}
$$

**$\log Z(x)$ 在差中消去**——因为同一 $x$ 的配分函数相同。这是 DPO 无需显式 RM 的数学根源。

### 2.4 DPO 损失的导出

把 $\pi^*$ 替换为 $\pi_\theta$，对偏好数据最大似然：

$$
\max_\theta \mathbb{E}_{(x, y_w, y_l)} \log \sigma\left( \beta \log \frac{\pi_\theta(y_w|x)}{\pi_{\text{ref}}(y_w|x)} - \beta \log \frac{\pi_\theta(y_l|x)}{\pi_{\text{ref}}(y_l|x)} \right)
$$

等价于最小化负对数似然：

$$
\boxed{\mathcal{L}_{\text{DPO}}(\theta) = -\mathbb{E}_{(x, y_w, y_l)} \log \sigma\left( \beta \left( \log \frac{\pi_\theta(y_w|x)}{\pi_{\text{ref}}(y_w|x)} - \log \frac{\pi_\theta(y_l|x)}{\pi_{\text{ref}}(y_l|x)} \right) \right)}
$$

### 2.5 DPO 的梯度

对 $\theta$ 求梯度（记 $\hat{r}_\theta(x,y) = \beta \log \frac{\pi_\theta(y|x)}{\pi_{\text{ref}}(y|x)}$）：

$$
\nabla_\theta \mathcal{L}_{\text{DPO}} = -\mathbb{E} \left[ \sigma(\hat{r}_\theta(x, y_l) - \hat{r}_\theta(x, y_w)) \cdot \beta \left( \nabla_\theta \log \pi_\theta(y_w|x) - \nabla_\theta \log \pi_\theta(y_l|x) \right) \right]
$$

**直观**：
- $\sigma(\hat{r}_l - \hat{r}_w)$ 是"当前模型判错"的程度（接近 1 表示 $y_l$ 隐式奖励高于 $y_w$，错得严重）；
- 梯度增大 $\log \pi_\theta(y_w)$（提高偏好回答概率），减小 $\log \pi_\theta(y_l)$（降低不偏好回答概率）；
- 权重由"错的程度"调节，错得越严重梯度越大。

这与 RLHF 中"提高高奖励回答概率"一致，但用离数据梯度直接表达，无需在线采样。

### 2.6 隐式奖励与显式 RM 的等价

DPO 训练后，$\hat{r}_\theta(x, y) = \beta \log \frac{\pi_\theta(y|x)}{\pi_{\text{ref}}(y|x)}$ 是隐式学到的奖励。由推导，最优时 $\hat{r}_\theta$ 与真实奖励 $r$ 只差一个 $x$ 相关常数 $\beta \log Z(x)$，而在偏好对差中常数消去，故 $\hat{r}_\theta$ 与 $r$ 在排序上等价——这就是 DPO 学到的隐式奖励可用于排序、评估的理论依据。

### 2.7 IPO 的等周约束

DPO 的 sigmoid 损失在偏好确定时无界（logit 差越大 loss 越小，鼓励无限放大）。IPO 改为让隐式奖励差逼近一个固定目标：

$$
\mathcal{L}_{\text{IPO}} = \mathbb{E}\left[ \left( \hat{r}_\theta(x, y_w) - \hat{r}_\theta(x, y_l) - \frac{1}{2\beta} \right)^2 \right]
$$

目标值 $1/(2\beta)$ 来自理论分析（在偏好概率 $\sigma(\Delta r) = \sigma(1/(2\beta))$ 时最优）。IPO 避免了 DPO 的"无限放大"过拟合。

### 2.8 SimPO 的长度归一与 margin

SimPO 隐式奖励 $\hat{r}(x, y) = \frac{\beta}{|y|} \log \pi_\theta(y|x)$ 是**序列平均 logprob**。长度归一的作用：原 DPO 的 $\log \pi_\theta(y|x) = \sum_t \log \pi_\theta(y_t|x, y_{<t})$ 对长序列天然更负（更多项相加），导致长回答隐式奖励低（偏向短回答）。除以 $|y|$ 归一后，长短期公平。

margin $\gamma$：DPO 中 $\sigma$ 只要求 $\hat{r}_w > \hat{r}_l$ 即可，SimPO 加 $\gamma$ 要求 $\hat{r}_w - \hat{r}_l > \gamma$，强制偏好回答"显著"高于负样本，提升判别力。

---

## 三、代码实现

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

# ============================================================
# 1. 计算 response 部分的 token logprob
# ============================================================
def get_response_logprob(model, input_ids, response_mask):
    """
    input_ids: (B, T)  prompt+response 拼接
    response_mask: (B, T)  1=response token, 0=prompt/pad
    return: (B,)  response 部分的 sum logprob
    """
    logits = model(input_ids).logits[:, :-1, :]          # 预测下一个 token
    target = input_ids[:, 1:]
    logprobs = F.log_softmax(logits, dim=-1)
    # 取对应 token 的 logprob
    token_logprob = logprobs.gather(2, target.unsqueeze(-1)).squeeze(-1)  # (B, T-1)
    mask = response_mask[:, 1:].float()
    return (token_logprob * mask).sum(dim=1)              # (B,) response 总 logprob


# ============================================================
# 2. DPO 损失
# ============================================================
def dpo_loss(policy_model, ref_model, batch, beta=0.1):
    """
    batch 包含:
      chosen_ids, chosen_mask (prompt+chosen response)
      rejected_ids, rejected_mask
    """
    # 当前策略的 logprob
    logp_w = get_response_logprob(policy_model, batch["chosen_ids"], batch["chosen_resp_mask"])
    logp_l = get_response_logprob(policy_model, batch["rejected_ids"], batch["rejected_resp_mask"])
    # 参考模型(冻结, no_grad)的 logprob
    with torch.no_grad():
        ref_logp_w = get_response_logprob(ref_model, batch["chosen_ids"], batch["chosen_resp_mask"])
        ref_logp_l = get_response_logprob(ref_model, batch["rejected_ids"], batch["rejected_resp_mask"])

    # 隐式奖励 = beta * (log pi - log pi_ref)
    r_w = beta * (logp_w - ref_logp_w)
    r_l = beta * (logp_l - ref_logp_l)

    # DPO sigmoid loss
    loss = -F.logsigmoid(r_w - r_l).mean()

    # 监控指标
    with torch.no_grad():
        chosen_reward = r_w.mean()
        rejected_reward = r_l.mean()
        accuracy = (r_w > r_l).float().mean()
    return loss, {"chosen_reward": chosen_reward, "rejected_reward": rejected_reward,
                  "margin": chosen_reward - rejected_reward, "acc": accuracy}


# ============================================================
# 3. SimPO 损失(无参考模型, 长度归一 + margin)
# ============================================================
def simpo_loss(policy_model, batch, beta=2.0, gamma=0.5):
    """SimPO: 无需 ref_model, 用序列平均 logprob 作隐式奖励"""
    logp_w = get_response_logprob(policy_model, batch["chosen_ids"], batch["chosen_resp_mask"])
    logp_l = get_response_logprob(policy_model, batch["rejected_ids"], batch["rejected_resp_mask"])

    # 长度归一: 除以 response token 数
    len_w = batch["chosen_resp_mask"].sum(dim=1).float()
    len_l = batch["rejected_resp_mask"].sum(dim=1).float()

    r_w = beta * logp_w / len_w
    r_l = beta * logp_l / len_l

    # 加 margin gamma
    loss = -F.logsigmoid(r_w - r_l - gamma).mean()
    return loss


# ============================================================
# 4. KTO 损失(非成对二元反馈)
# ============================================================
def kto_loss(policy_model, ref_model, batch, beta=0.1, lam=1.0):
    """
    batch 含两类样本:
      desirable (好, label=1) 与 undesirable (坏, label=0)
    每个样本独立(非成对)
    """
    logp = get_response_logprob(policy_model, batch["ids"], batch["resp_mask"])
    with torch.no_grad():
        ref_logp = get_response_logprob(ref_model, batch["ids"], batch["resp_mask"])
    r = beta * (logp - ref_logp)                          # 隐式奖励 (B,)

    # z_ref: 参考 KL 的近似(用 batch 内 r 的均值作为锚点)
    z_ref = r.detach().mean()

    label = batch["label"]                                # (B,) 1=好 0=坏
    # 好样本: 希望 r 高于 z_ref; 坏样本: 希望 r 低于 z_ref
    # 损失厌恶: 坏样本权重 lambda > 1
    loss_pos = -F.logsigmoid(r - z_ref) * label
    loss_neg = -F.logsigmoid(z_ref - r) * (1 - label) * lam
    return (loss_pos + loss_neg).mean()


# ============================================================
# 5. IPO 损失(等周约束, 抗过拟合)
# ============================================================
def ipo_loss(policy_model, ref_model, batch, beta=0.1):
    logp_w = get_response_logprob(policy_model, batch["chosen_ids"], batch["chosen_resp_mask"])
    logp_l = get_response_logprob(policy_model, batch["rejected_ids"], batch["rejected_resp_mask"])
    with torch.no_grad():
        ref_logp_w = get_response_logprob(ref_model, batch["chosen_ids"], batch["chosen_resp_mask"])
        ref_logp_l = get_response_logprob(ref_model, batch["rejected_ids"], batch["rejected_resp_mask"])

    r_w = beta * (logp_w - ref_logp_w)
    r_l = beta * (logp_l - ref_logp_l)
    # IPO: 让奖励差逼近 1/(2*beta), 而非无限大
    target = 1.0 / (2 * beta)
    loss = ((r_w - r_l - target) ** 2).mean()
    return loss


# ============================================================
# 6. ORPO 损失(SFT + odds ratio, 无参考, 单阶段)
# ============================================================
def orpo_loss(policy_model, batch, lam=0.5):
    """
    SFT loss on chosen + odds ratio penalty
    """
    # 1. SFT loss on chosen (NLL of chosen response)
    chosen_ids = batch["chosen_ids"]
    logits = policy_model(chosen_ids).logits[:, :-1, :]
    target = chosen_ids[:, 1:]
    sft = F.cross_entropy(logits.reshape(-1, logits.size(-1)), target.reshape(-1), reduction="none")
    sft_mask = batch["chosen_resp_mask"][:, 1:].float().reshape(-1)
    sft_loss = (sft * sft_mask).sum() / sft_mask.sum()

    # 2. Odds ratio: log( p(chosen)/(1-p(chosen)) ) - log( p(rejected)/(1-p(rejected)) )
    with torch.no_grad():
        pass
    # 简化: 用 logprob 近似 odds
    logp_w = get_response_logprob(policy_model, batch["chosen_ids"], batch["chosen_resp_mask"])
    logp_l = get_response_logprob(policy_model, batch["rejected_ids"], batch["rejected_resp_mask"])
    # odds = p/(1-p), log_odds ≈ logp - log(1-exp(logp))  (近似)
    log_odds_w = logp_w - torch.log1p(-torch.exp(logp_w).clamp(max=0.999))
    log_odds_l = logp_l - torch.log1p(-torch.exp(logp_l).clamp(max=0.999))
    # odds ratio penalty: -log sigmoid(log_odds_w - log_odds_l)
    or_loss = -F.logsigmoid(log_odds_w - log_odds_l).mean()

    return sft_loss + lam * or_loss


# ============================================================
# 7. DPO 训练循环
# ============================================================
def train_dpo(policy_model, ref_model, dataloader, optimizer, beta=0.1, epochs=2):
    ref_model.eval()
    for epoch in range(epochs):
        for batch in dataloader:
            loss, metrics = dpo_loss(policy_model, ref_model, batch, beta=beta)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(policy_model.parameters(), 1.0)
            optimizer.step()
            print(f"loss={loss.item():.4f} "
                  f"chosen_r={metrics['chosen_reward']:.3f} "
                  f"rejected_r={metrics['rejected_reward']:.3f} "
                  f"acc={metrics['acc']:.3f}")
```

**代码讲解**：
- `get_response_logprob` 用 `log_softmax` 而非 `log(softmax)`，数值稳定；只在 response mask 部分累加 logprob。
- DPO 中参考模型必须 `no_grad` 且 `eval()`，确保梯度只流回策略。
- 监控 `acc`（隐式奖励对偏好对的判别准确率）与 `margin`（偏好回答与负样本的奖励差），训练正常时二者应上升。
- SimPO 的 `beta` 含义与 DPO 不同（SimPO 通常更大，2.0~2.5），因为除以了长度。
- KTO 的 `z_ref` 是锚点，可用 batch 均值或全局统计；`lam` 体现损失厌恶。
- ORPO 的 odds 用 `log1p(-exp(logp))` 近似，需 clamp 防数值问题。

---

## 四、可视化说明

### 4.1 DPO 推导链条

```
   RLHF 目标 (KL 约束奖励最大化)
            │
            │  Lagrangian 变分求解
            ▼
   最优策略闭式解: π* = (1/Z) π_ref · exp(r/β)
            │
            │  反参数化: r = β log(π*/π_ref) + β log Z
            ▼
   代入 Bradley-Terry: P(y_w≻y_l) = σ(r_w - r_l)
            │
            │  log Z(x) 在差中消去 ★关键★
            ▼
   DPO 损失: -log σ( β log(π_θ(y_w)/π_ref(y_w)) - β log(π_θ(y_l)/π_ref(y_l)) )
            │
            │  监督学习, 无需 RM, 无需采样
            ▼
   直接用偏好对训练策略
```

### 4.2 DPO vs RLHF-PPO 流程对比

```
RLHF-PPO:
  SFT模型 → 训练RM → [actor采样→RM打分→KL惩罚→GAE→PPO更新] (在线, 4模型, 复杂)

DPO:
  SFT模型 → [偏好对→算π_θ与π_ref的logprob→sigmoid loss] (离线, 2模型, 简单)
              ↑
   只需前向算 logprob, 无采样, 无 critic, 无 reward model
```

### 4.3 隐式奖励的几何

```
隐式奖励  r̂(x,y) = β log(π_θ(y|x) / π_ref(y|x))

            π_θ 概率
              │
   π_θ > π_ref │  r̂ > 0 (策略偏好此回答, 提升)
              │   ↗
   ───────────┼──────── π_ref 基线
              │  ↘
   π_θ < π_ref │  r̂ < 0 (策略回避此回答, 降低)
              │
   DPO 让 chosen 的 r̂ ↑, rejected 的 r̂ ↓
```

### 4.4 β 的影响

```
   loss
     │
     │  β 小(0.01): 激进, 易过度优化
     │      ╲
     │       ╲________
     │
     │  β 中(0.1): 平衡(推荐起点)
     │      ╲___
     │          ╲____
     │
     │  β 大(1.0): 保守, 对齐弱
     │      ────________
     │
     └──────────────────→ steps
   小β收敛快但易崩; 大β稳定但上限低
```

### 4.5 各变体的"维度"定位

```
                        需要参考模型
                            │
                  DPO ●     │     ● IPO
                   KTO ●    │
                            │
   ─────────────────────────┼─────────────────────
   成对数据                  │            非成对数据
                            │
                  SimPO ●   │     ● KTO(非成对)
                  ORPO ●    │
                            ▼
                       无需参考模型

  DPO/IPO: 成对+参考(经典)
  KTO: 非成对(二元反馈), 可有/无参考
  SimPO/ORPO: 无参考(省显存), SimPO成对+长度归一, ORPO单阶段融合SFT
```

---

## 五、常见问题与陷阱

1. **β 过小导致过度优化**：β=0.01 时策略大幅偏离参考，输出重复、退化、乱码。监控 KL（$\log\frac{\pi_\theta}{\pi_{\text{ref}}}$）与生成质量，超过阈值（如 -5 nats）即增大 β。

2. **DPO 让模型变"短视"或变长**：DPO 原始形式未长度归一，可能偏向短回答（短序列 logprob 总和更接近 0）。用 SimPO 的长度归一，或在数据中控制长度平衡。

3. **参考模型与策略初始化相同导致初期 loss=0**：DPO 训练初始时 $\pi_\theta = \pi_{\text{ref}}$，隐式奖励差为 0，loss = $-\log\sigma(0) = \log 2$。这是正常的，随训练下降。若 loss 不降，检查 logprob 计算是否正确。

4. **response mask 错误**：若把 prompt 部分也算入 logprob，隐式奖励被 prompt 概率污染（prompt 在 chosen/rejected 中相同，会引入虚假信号或抵消）。必须严格只在 response 部分算 logprob。

5. **DPO 后能力下降（遗忘 SFT）**：DPO 只看偏好对，不看回答正确性。在 DPO loss 加 SFT 项：$\mathcal{L} = \mathcal{L}_{\text{DPO}} + \alpha \mathcal{L}_{\text{SFT}}(y_w)$，或用 ORPO 单阶段融合。

6. **偏好数据质量差导致 DPO 学到错误偏好**：DPO 是监督学习，数据噪声直接进模型。需严格清洗偏好数据，去掉标注不一致的对（多标注者一致性筛选）。

7. **KTO 的 $z_{\text{ref}}$ 锚点选择不当**：$z_{\text{ref}}$ 是好/坏样本的分界，若用 batch 均值在小 batch 下噪声大。可用全局滑动平均或预计算。

8. **SimPO 的 margin γ 过大导致训练停滞**：γ 太大时 $\sigma(r_w - r_l - \gamma)$ 长期接近 0，梯度消失。γ 典型 0.5~1.0，需根据 reward margin 动态调整。

9. **ORPO 的 odds 数值不稳定**：$\log(1 - \exp(\text{logp}))$ 在 logp 接近 0 时数值不稳，需 clamp。长序列下 logp 很负，odds 近似可能失真。

10. **用 DPO 隐式奖励做评估时的尺度问题**：$\hat{r}_\theta$ 的绝对尺度依赖 β 与训练进度，跨模型比较需归一化。但排序（$y_w$ 的 $\hat{r}$ 是否 > $y_l$）是可靠信号。

---

## 六、实践练习

完成以下练习巩固所学内容：

1. **实现 DPO 损失并验证推导**（🟢入门）：用小 GPT 实现 DPO，验证初始 loss = $\log 2$（$\pi_\theta = \pi_{\text{ref}}$ 时）。在 toy 偏好数据上训练，监控 `acc` 与 `margin` 曲线。

2. **DPO vs SimPO 对比**（🟡进阶）：在 Anthropic HH-RLHF 上分别用 DPO（有参考）与 SimPO（无参考、长度归一）训练，对比显存占用、训练速度、生成质量与长度分布。分析长度偏置是否被 SimPO 缓解。

3. **β 敏感性实验**（🔴高级）：在 β ∈ {0.01, 0.1, 0.5, 1.0} 下训练 DPO，监控 KL、reward margin、生成质量（用评测基准）。绘制 β-质量曲线，找最优 β。讨论 β 与 RLHF 中 KL 系数的对应关系。

4. **KTO 非成对实验**（⚫专家）：将成对偏好数据拆为非成对二元标签，用 KTO 训练，对比与 DPO 的质量。分析损失厌恶系数 λ 对训练稳定性的影响。进一步尝试 ORPO 单阶段训练，对比两阶段 SFT+DPO 与单阶段 ORPO 的效率与质量。

---

## 七、小结

本节核心要点：

- DPO 通过四步重参数化（KL 约束目标 → 闭式解 → 反参数化 → 代入 Bradley-Terry），把 RLHF 的 RL 问题转化为监督分类，无需显式 RM、无需在线采样。
- 关键数学：最优策略 $\pi^* = \frac{1}{Z}\pi_{\text{ref}}\exp(r/\beta)$，反解得 $r = \beta\log\frac{\pi^*}{\pi_{\text{ref}}} + \beta\log Z$，$\log Z$ 在偏好对差中消去。
- DPO 损失 $-\log\sigma(\beta\log\frac{\pi_\theta(y_w)}{\pi_{\text{ref}}(y_w)} - \beta\log\frac{\pi_\theta(y_l)}{\pi_{\text{ref}}(y_l)})$，β 控制 KL 约束强度，参考模型提供基线。
- 隐式奖励 $\hat{r}_\theta = \beta\log\frac{\pi_\theta}{\pi_{\text{ref}}}$ 与显式 RM 在排序上等价，可提取用于评估。
- 变体：KTO（非成对/损失厌恶）、IPO（等周约束抗过拟合）、SimPO（无参考/长度归一）、ORPO（无参考/SFT 融合单阶段），各有适用场景。
- 实践坑：β 过小过度优化、长度偏置、参考模型依赖、能力遗忘，靠 β 调参、长度归一、SFT 联合、SimPO/ORPO 等手段应对。

---

## 八、扩展阅读

- 📄 **论文**：[Direct Preference Optimization: Your Language Model is Secretly a Reward Model (Rafailov et al.)](https://arxiv.org/abs/2305.18290) - DPO 原始论文，本节核心。
- 📄 **论文**：[From r to Q*: Your Language Model is Secretly a Q-Function](https://arxiv.org/abs/2404.12358) - DPO 隐式奖励与 Q 函数关系。
- 📄 **论文**：[KTO: Model Alignment as Prospect Theoretic Optimization (Ethayarajh et al.)](https://arxiv.org/abs/2402.01306) - KTO 非成对对齐。
- 📄 **论文**：[A General Theoretical Paradigm to Understand Learning from Human Feedback (IPO, Azar et al.)](https://arxiv.org/abs/2310.12036) - IPO 等周约束。
- 📄 **论文**：[SimPO: Simple Preference Optimization with a Reference-Free Reward (Meng et al.)](https://arxiv.org/abs/2405.14734) - SimPO 无参考长度归一。
- 📄 **论文**：[ORPO: Monolithic Preference Optimization without Reference Model (Hong et al.)](https://arxiv.org/abs/2403.07691) - ORPO 单阶段 SFT+偏好融合。
- 📄 **论文**：[SLiC-HF: Sequence Likelihood Calibration with Human Feedback (Zhao et al.)](https://arxiv.org/abs/2305.10425) - 早期直接对齐方法。
- 📄 **论文**：[RRHF: Rank Responses to Align Language Models with Human Feedback](https://arxiv.org/abs/2304.05302) - 排序损失对齐。
- 📄 **论文**：[Iterative DPO (Self-Rewarding Language Models)](https://arxiv.org/abs/2401.10020) - 迭代 DPO 与自我奖励。
- 📄 **论文**：[Exponential Moving Average Speeds Up DPO Optimization](https://arxiv.org/abs/2404.03215) - DPO 训练优化技巧。
- 🔗 **资源**：[TRL DPO Trainer](https://huggingface.co/docs/trl/dpo_trainer) - HuggingFace DPO/KTO/SimPO/ORPO 实现。
- 🔗 **资源**：[LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory) - 多种对齐方法实现。
- ➡️ **下一节**：（LLM 专题对齐部分完结，后续高效适配与推理优化）
