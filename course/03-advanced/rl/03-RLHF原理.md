---
title: "RLHF原理"
module: "rl"
stage: "advanced"
difficulty: "专家"
duration: "3小时"
prerequisites: ["深度强化学习", "大语言模型", "PPO基础"]
learning_objectives:
  - "理解 RLHF（人类反馈强化学习）的动机与三阶段流程"
  - "掌握奖励模型的训练目标与数据形式"
  - "理解 PPO 在 RLHF 中的作用与 KL 惩罚的目的"
  - "实现简化版 RLHF demo（奖励模型 + 策略优化）"
status: "未开始"
created_at: "2026-08-08"
---

# RLHF原理

> 难度：专家 | 时长：3小时 | 状态：未开始

## 学习目标

完成本课程后，你将能够：
1. 解释 RLHF 的三阶段：SFT、奖励建模、RL 微调
2. 描述奖励模型的训练数据与对比损失
3. 理解 PPO 算法在 RLHF 中的应用及 KL 惩罚的作用
4. 实现简化版 RLHF 流程 demo

## 前置知识

- DQN 与策略梯度基础
- 大语言模型与微调
- PPO 算法概念

---

## 一、概念讲解

**RLHF（Reinforcement Learning from Human Feedback，人类反馈强化学习）** 是让 LLM 对齐人类偏好的核心技术，ChatGPT 的关键成功因素之一。它通过人类对模型输出的偏好数据训练奖励模型，再用 RL 优化策略。

### 1.1 为什么需要 RLHF

预训练 LLM 学会了"续写文本"，但不会"遵循指令"或"表现得有礼貌"。问题：

- 输出可能有害、不真实、有偏见
- 不知道用户想要什么风格
- 不会拒绝不当请求

**监督微调（SFT）** 能教模型遵循指令，但高质量标注昂贵。RLHF 用"偏好排序"代替"标准答案"，标注成本低，且能捕捉主观偏好。

### 1.2 RLHF 三阶段

**阶段一：监督微调（SFT）**

用少量高质量"指令-回答"对微调预训练模型，让它学会指令跟随格式。

**阶段二：奖励模型（Reward Model, RM）训练**

让 SFT 模型对同一 prompt 生成多个回答，人类排序（如 A > B > C）。训练一个奖励模型 $r_\phi(x, y)$，给定 prompt $x$ 与回答 $y$，输出标量奖励。目标是让奖励与人类排序一致。

**阶段三：RL 微调（通常用 PPO）**

用奖励模型作为奖励函数，用 PPO 优化 SFT 模型，使其生成高奖励回答。同时加 KL 惩罚防止策略偏离 SFT 太远（避免崩溃或胡言乱语）。

### 1.3 奖励模型训练

数据形式：$(x, y_w, y_l)$，其中 $y_w$ 是人类偏好的回答（win），$y_l$ 是不偏好的（lose）。

损失（Bradley-Terry 模型）：

$$
\mathcal{L}_{\text{RM}} = -\log \sigma(r_\phi(x, y_w) - r_\phi(x, y_l))
$$

即让偏好回答的奖励高于不偏好回答。

### 1.4 PPO 与 KL 惩罚

RL 微调的目标：

$$
\max_\theta \mathbb{E}_{x \sim D, y \sim \pi_\theta(\cdot|x)}[r_\phi(x, y)] - \beta D_{\text{KL}}(\pi_\theta \| \pi_{\text{SFT}})
$$

- 第一项：最大化奖励
- 第二项：KL 惩罚，防止 $\pi_\theta$ 偏离 $\pi_{\text{SFT}}$ 太远

**PPO 流程**：

1. 用当前策略 $\pi_\theta$ 采样回答 $y$
2. 用奖励模型算 $r_\phi(x, y)$，减去 KL 惩罚得最终奖励
3. 用价值网络估计优势函数
4. 用 clipped surrogate 目标更新 $\theta$

### 1.5 DPO 简化

**DPO**（Direct Preference Optimization）跳过显式奖励模型，直接用偏好数据优化策略：

$$
\mathcal{L}_{\text{DPO}} = -\log \sigma\left(\beta \log \frac{\pi_\theta(y_w|x)}{\pi_{\text{SFT}}(y_w|x)} - \beta \log \frac{\pi_\theta(y_l|x)}{\pi_{\text{SFT}}(y_l|x)}\right)
$$

更简单稳定，无需训练 RM 与 PPO，是当前主流方法之一。

---

## 二、数学原理

**奖励模型损失**（Bradley-Terry）：

$$
\mathcal{L}_{\text{RM}}(\phi) = -\mathbb{E}_{(x, y_w, y_l)}\left[\log \sigma(r_\phi(x, y_w) - r_\phi(x, y_l))\right]
$$

直觉：让 $r_\phi(x, y_w) > r_\phi(x, y_l)$，$\sigma$ 把差值映射到 $(0,1)$，取 $-\log$ 即二元交叉熵。

**PPO 目标**：

$$
\mathcal{L}_{\text{PPO}}(\theta) = \mathbb{E}\left[\min\left(\rho_t \hat{A}_t,\, \text{clip}(\rho_t, 1-\epsilon, 1+\epsilon) \hat{A}_t\right)\right]
$$

其中 $\rho_t = \frac{\pi_\theta(a_t|s_t)}{\pi_{\theta_{\text{old}}}(a_t|s_t)}$ 是重要性比，$\hat{A}_t$ 是优势函数。

**KL 惩罚**：

$$
r_{\text{final}} = r_\phi(x, y) - \beta \log \frac{\pi_\theta(y|x)}{\pi_{\text{SFT}}(y|x)}
$$

$\beta$ 控制偏离程度。当 $\pi_\theta$ 与 $\pi_{\text{SFT}}$ 差异越大，惩罚越重。

**优势函数估计**（简化）：

$$
\hat{A}_t = r_{\text{final}} - V_\psi(s_t)
$$

$V_\psi$ 是价值网络，$s_t$ 是当前状态（已生成 token 序列）。

---

## 三、代码实现

完整代码见 `03-RLHF原理.py`。核心片段：

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

# 奖励模型：把 prompt + response 编码为标量奖励
class RewardModel(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, embed_dim)
        self.net = nn.Sequential(
            nn.Linear(embed_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, tokens):
        # tokens: (B, L) -> (B,) 标量奖励
        x = self.emb(tokens).mean(dim=1)
        return self.net(x).squeeze(-1)

# 奖励模型损失
def reward_model_loss(rm, prompt, y_win, y_lose):
    r_win = rm(torch.cat([prompt, y_win], dim=1))
    r_lose = rm(torch.cat([prompt, y_lose], dim=1))
    # Bradley-Terry: log sigmoid(r_win - r_lose)
    return -F.logsigmoid(r_win - r_lose).mean()

# 简化 PPO 更新（单步）
def ppo_update(policy, old_policy, rm, prompt, beta=0.1, eps_clip=0.2):
    # 采样回答
    response = policy.sample(prompt)
    # 奖励
    r = rm(torch.cat([prompt, response], dim=1))
    # KL 惩罚（用 log prob 比值近似）
    log_ratio = policy.log_prob(response, prompt) - old_policy.log_prob(response, prompt)
    kl = log_ratio.mean()
    final_r = r - beta * kl
    # 简化优势 = final_r（无价值网络）
    advantage = final_r
    # PPO clipped 目标
    ratio = log_ratio.exp()
    loss = -torch.min(
        ratio * advantage,
        torch.clamp(ratio, 1 - eps_clip, 1 + eps_clip) * advantage,
    ).mean()
    return loss

# 简化策略（语言模型）
class TinyPolicy(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, embed_dim)
        self.rnn = nn.GRU(embed_dim, hidden, batch_first=True)
        self.head = nn.Linear(hidden, vocab_size)
        self.vocab_size = vocab_size

    def forward(self, tokens):
        x = self.emb(tokens)
        h, _ = self.rnn(x)
        return self.head(h)

    def sample(self, prompt, max_len=5):
        # 简化：贪心采样
        out = prompt
        for _ in range(max_len):
            logits = self.forward(out)[:, -1, :]
            nxt = logits.argmax(dim=-1, keepdim=True)
            out = torch.cat([out, nxt], dim=1)
        return out[:, prompt.size(1):]  # 只返回生成的部分
```

**代码讲解**：
- `RewardModel`：把 prompt+response 编码为标量
- `reward_model_loss`：Bradley-Terry 损失，让偏好回答奖励更高
- `ppo_update`：简化 PPO，用 KL 惩罚防止偏离
- `TinyPolicy`：简化语言模型，GRU + 投影

---

## 四、可视化说明

```
RLHF 三阶段流程：

  阶段 1: SFT（监督微调）
  预训练模型 + 指令数据 ──> SFT 模型 π_SFT

  阶段 2: 奖励模型训练
  prompt ──> π_SFT ──> 生成多个回答 ──> 人类排序
       (x, y_w, y_l) ──> 训练 RM ──> r_φ(x, y)

  阶段 3: PPO 微调
  prompt ──> π_θ ──> 回答 y
                       │
                r_φ(x, y) - β·KL(π_θ||π_SFT)
                       │
                   PPO 更新 θ
                       │
                  对齐后的 π_θ

奖励模型训练数据：
  Prompt: "什么是 AI?"
  回答 A: "AI 是人工智能..."  (人类偏好: 好)
  回答 B: "不知道"             (人类偏好: 差)
  -> r(A) 应 > r(B)

KL 惩罚的作用：
  无 KL: π_θ 可能学到"刷分"行为（如重复关键词骗奖励）
  有 KL: 限制 π_θ 与 π_SFT 距离，保持语言流畅性
```

---

## 五、常见问题与陷阱

1. **奖励模型过拟合**：RM 在小数据上易过拟合，需正则化与验证集监控。
2. **奖励黑客（Reward Hacking）**：策略找到 RM 漏洞刷分，输出无意义但高奖励。KL 惩罚缓解。
3. **KL 系数过大**：$\beta$ 过大导致策略几乎不更新；过小失去约束。常用 0.01-0.1。
4. **PPO 训练不稳**：学习率、clip 范围、价值网络系数都需调参。
5. **偏好数据主观性**：不同标注者可能矛盾，需多人标注 + 一致性检查。

---

## 六、实践练习

完成以下练习巩固所学内容：

1. **奖励模型训练**（🟢入门）：在合成偏好数据上训练 RM，验证 $r(y_w) > r(y_l)$。
2. **简化 PPO**（🟡进阶）：用奖励模型作为奖励，PPO 优化简化策略，观察奖励上升。
3. **DPO 对比**（🔴高级）：实现 DPO 损失，对比与 RLHF（PPO）的训练复杂度与效果。

---

## 七、小结

本节核心要点：
- RLHF 通过人类偏好数据对齐 LLM 与人类价值观
- 三阶段：SFT → 奖励模型 → PPO 微调
- 奖励模型用 Bradley-Terry 损失学习偏好排序
- PPO 加 KL 惩罚防止策略偏离 SFT，避免奖励黑客
- DPO 跳过显式 RM，直接用偏好数据优化，更简单

---

## 八、扩展阅读

- 📄 **论文**：[Training language models to follow instructions (InstructGPT)](https://arxiv.org/abs/2203.02155) - RLHF 在 GPT 上的应用
- 📄 **论文**：[Direct Preference Optimization (DPO)](https://arxiv.org/abs/2305.18290) - 无需 RM 的偏好优化
- 📄 **论文**：[Constitutional AI (CAI)](https://arxiv.org/abs/2212.08073) - 用 AI 反馈替代人类反馈
- 📄 **论文**：[PPO](https://arxiv.org/abs/1707.06347) - Proximal Policy Optimization
- ➡️ **回到模块首页**：[阶段三 README](../README.md)
