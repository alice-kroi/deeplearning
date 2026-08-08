---
title: "对齐技术RLHF"
module: "llm"
stage: "advanced"
difficulty: "专家"
duration: "3小时"
prerequisites: ["预训练技术", "强化学习基础(PPO/策略梯度)", "大语言模型生成", "KL散度", "交叉熵损失"]
learning_objectives:
  - "掌握 RLHF 三阶段(SFT→RM→PPO)的完整流程与各阶段数据形式"
  - "理解 Bradley-Terry 模型与 pairwise reward loss 的概率基础"
  - "掌握 PPO 在 RLHF 中的四模型架构、KL 惩罚、GAE 优势估计与裁剪目标"
  - "理解 RLAIF 与宪法 AI 的思想及对齐税、奖励 hacking 等实践问题"
  - "推导 Bradley-Terry 概率、PPO clipped objective 与 KL 约束目标的完整形式"
status: "未开始"
created_at: "2026-08-08"
---

# 对齐技术RLHF

> 难度：专家 | 时长：3小时 | 状态：未开始

## 学习目标

完成本课程后，你将能够：

1. 描述 RLHF 三阶段（SFT、奖励建模、PPO）的数据形式、目标函数与衔接关系；
2. 推导 Bradley-Terry 模型与 pairwise reward loss，解释 RM 过拟合的原因；
3. 画出 PPO-RLHF 的四模型（actor/critic/reward/reference）数据流，说明 KL 惩罚的作用；
4. 推导 GAE 优势估计与 PPO clipped surrogate objective；
5. 识别对齐税、奖励 hacking、KL 系数调参等实践问题并给出对策。

## 前置知识

- 强化学习基础（策略梯度、价值函数、PPO，见 `03-advanced/rl`）
- 预训练 LLM 与 SFT 微调（见 `01-预训练技术.md`）
- KL 散度与交叉熵
- 自回归生成与采样

---

## 一、概念讲解

预训练 LLM 学会"续写"，但不会"遵循指令""拒绝有害请求""用 Helpful 风格回答"。**对齐（Alignment）** 就是把人类偏好注入模型，让输出"有用、诚实、无害"（HHH）。RLHF（Reinforcement Learning from Human Feedback）是 ChatGPT 的关键技术，也是当前最主流的对齐范式。

### 1.1 三阶段总览

```
阶段1 SFT                阶段2 奖励建模 RM        阶段3 PPO
预训练LLM  ──指令数据──>  SFT模型  ──偏好数据──>  奖励模型  ──RL──>  对齐模型
(续写)                   (指令跟随)              (打分)             (偏好优化)
```

**阶段一：监督微调（SFT, Supervised Fine-Tuning）**

用少量高质量"指令-回答"对微调预训练模型，让它学会指令跟随的格式与基本风格。数据形式：

```
<|user|> 请用三句话解释量子纠缠 <|assistant|> 量子纠缠是...
```

用 chat template 拼成单一序列，只在 assistant 部分计算 loss（user 部分 mask 掉）。SFT 是"教格式"，不是"教全部能力"——能力主要来自预训练，SFT 只是激活。

**阶段二：奖励建模（Reward Model, RM）**

对同一 prompt $x$，让 SFT 模型生成多个回答 $\{y_1, \dots, y_K\}$，人类排序（如 $y_1 \succ y_2 \succ \dots$）。训练一个奖励模型 $r_\phi(x, y)$，输入 prompt + 回答，输出标量奖励，使奖励与人类排序一致。通常用 SFT 模型初始化，把 LM head 换成 1 维输出 head。

**阶段三：RL 微调（通常用 PPO）**

把 SFT 模型作为初始策略 $\pi_{\text{SFT}}$，用 RM 作为奖励函数，用 PPO 优化策略 $\pi_\theta$，最大化奖励同时用 KL 惩罚防止偏离 SFT 太远。得到最终对齐模型 $\pi_{\text{RLHF}}$。

### 1.2 SFT 的细节与陷阱

**指令数据格式（Chat Template）**：不同模型用不同模板（Llama 用 `<|im_start|>`、Qwen 用 `<|im_start|>`、ChatML 通用）。关键：**只在 assistant token 上算 loss**，user 部分用 `ignore_index=-100` mask。否则模型学着"模仿用户提问"，能力反而退化。

**指令数据质量 > 数量**：LIMA 论文显示 1000 条高质量数据即可显著提升；而 5 万条低质量数据可能损害模型。质量维度：正确性、多样性、风格一致性、覆盖度。

**泛化性**：SFT 数据应覆盖多样任务（问答、写作、代码、推理、拒绝），否则模型在分布外任务上崩。指令风格要一致（统一助手人设），避免"人格分裂"。

**SFT 的局限**：SFT 教的是"模仿标准答案"，但很多偏好是主观的（更简洁、更礼貌、更安全），无法用单一答案表达。这正是 RLHF 用"偏好排序"的优势——只需比较，不需标准答案。

### 1.3 奖励建模（Reward Model）

**数据形式**：$(x, y_w, y_l)$，$y_w$ 是人类偏好的回答（win），$y_l$ 是不偏好的（lose）。从排序数据可拆出多对（A>B>C 拆出 (A,B),(A,C),(B,C)）。

**Bradley-Terry 模型**：假设人类偏好服从"奖励差的 logistic 概率"：

$$
P(y_w \succ y_l \mid x) = \sigma(r_\phi(x, y_w) - r_\phi(x, y_l))
$$

其中 $\sigma$ 是 sigmoid。最大似然得 pairwise loss：

$$
\mathcal{L}_{\text{RM}} = -\mathbb{E}_{(x,y_w,y_l)} \log \sigma(r_\phi(x, y_w) - r_\phi(x, y_l))
$$

**RM 过拟合**：RM 通常用与 SFT 同规模的模型，但偏好数据远少于预训练数据，极易过拟合。表现：训练集准确率接近 100%，但验证集下降；RM 学到"记住标注者 idiosyncrasy"而非通用偏好。对策：早停、正则、用更大但欠训练的 RM、集成多个 RM。

**RM 的尺度**：实践中 RM 质量决定 RLHF 上限。InstructGPT 发现 RM 比策略模型更大时效果更好（因为 RM 要"理解"才能打分），但成本高。现代做法常用同规模 RM + 多 RM 集成。

### 1.4 PPO 流程与四模型架构

RLHF-PPO 涉及**四个模型**同时在显存中：

| 模型 | 角色 | 是否训练 | 是否可替换 |
|------|------|---------|-----------|
| **Actor**（策略 $\pi_\theta$）| 生成回答 | 是 | 初始=SFT |
| **Critic**（价值 $V_\psi$）| 估计状态价值 | 是 | 初始=SFT(换head) |
| **Reward Model**（$r_\phi$）| 打分 | 否（冻结）| 阶段2训练好的 |
| **Reference**（$\pi_{\text{ref}}$）| KL 参考 | 否（冻结）| =SFT |

**一次 PPO 步骤**：

1. **Rollout**：从 prompt 池采 $x$，用 actor 采样 $y \sim \pi_\theta(\cdot \mid x)$；
2. **Reward**：用 RM 算 $r_\phi(x, y)$；
3. **KL 惩罚**：算 $\beta \log\frac{\pi_\theta(y\mid x)}{\pi_{\text{ref}}(y\mid x)}$，最终 reward $= r_\phi(x,y) - \beta \log\frac{\pi_\theta}{\pi_{\text{ref}}}$；
4. **价值估计**：用 critic 估 $V_\psi(x)$，算 GAE 优势 $\hat{A}$；
5. **PPO 更新**：用 clipped surrogate 目标更新 actor 与 critic。

**KL 惩罚的目的**：防止 actor 为追求高奖励而偏离 SFT 太远（如输出乱码骗过 RM，或过度冗长）。KL 项把 actor 拉回 SFT 附近，保留语言能力。KL 系数 $\beta$ 是关键超参。

### 1.5 RLAIF 与宪法 AI

**RLAIF（RL from AI Feedback）**：用大模型（如 GPT-4）代替人类标注偏好，大幅降低标注成本。适合大规模对齐，但受限于"标注模型"的能力上限。

**宪法 AI（Constitutional AI, Anthropic）**：用一组"宪法"原则（如"诚实""无害"）指导 AI 自我批评与修订：

1. 让模型生成回答；
2. 让模型用宪法原则自我批评（"这个回答是否诚实？"）；
3. 让模型根据批评修订回答；
4. 用"原回答 vs 修订回答"作为偏好对训练 RM；
5. 用 RM 做 RLHF。

优势：完全无需人类标注偏好，且原则可审计、可调整。Claude 系列采用此范式。

### 1.6 实践问题

**对齐税（Alignment Tax）**：RLHF 后模型在某些能力上反而下降（如代码、数学、知识回忆）。原因：RM 偏好"流畅、礼貌"而非"正确"，actor 为讨好 RM 牺牲能力。对策：混合 SFT loss（PPO + SFT 联合训练）、用更多样 RM、Iterative RLHF。

**奖励 Hacking（Reward Hacking）**：actor 找到 RM 的漏洞获取高奖励但实际质量差。典型：冗长回答（RM 偏好长回答）、重复套话、迎合 RM 的偏见。对策：控制回答长度（RM 训练时去长度偏置）、KL 惩罚、奖励模型集成、过度优化检测（reward-overoptimization 监控）。

**KL 系数 $\beta$ 调参**：$\beta$ 过小 → actor 偏离 SFT，奖励 hacking；$\beta$ 过大 → actor 不敢动，对齐无效。常用动态 $\beta$（自适应 KL：偏离超阈值就增大 $\beta$）。

**Iterative RLHF**：一轮 RLHF 后用新模型生成新偏好数据，再训 RM 再 RL，多轮迭代。每轮 RM 更准、对齐更深入。Anthropic、OpenAI 都采用迭代范式。

---

## 二、数学原理

### 2.1 Bradley-Terry 模型

假设回答 $y$ 有内在"质量分" $r(y)$，人类偏好 $y_w \succ y_l$ 的概率服从 logistic：

$$
P(y_w \succ y_l) = \sigma(r(y_w) - r(y_l)) = \frac{1}{1 + e^{-(r(y_w) - r(y_l))}}
$$

**最大似然推导**：给定偏好对集合 $\mathcal{D} = \{(x_i, y_w^i, y_l^i)\}$，似然：

$$
\mathcal{L}_{\text{lik}} = \prod_i \sigma(r_\phi(x_i, y_w^i) - r_\phi(x_i, y_l^i))
$$

负对数似然即 RM 损失：

$$
\mathcal{L}_{\text{RM}} = -\sum_i \log \sigma(r_\phi(x_i, y_w^i) - r_\phi(x_i, y_l^i))
$$

**与交叉熵的关系**：可视为二分类——"$y_w$ 比 $y_l$ 好"是正类，logit = $r(y_w) - r(y_l)$，等价于二元交叉熵。

### 2.2 RLHF 的 KL 约束目标

RLHF 优化的是"在 KL 约束下最大化奖励"：

$$
\max_\theta \mathbb{E}_{x \sim \mathcal{D}, y \sim \pi_\theta(\cdot \mid x)} \left[ r_\phi(x, y) \right] - \beta \, \mathbb{E}_{x} \left[ D_{\text{KL}}\left( \pi_\theta(\cdot \mid x) \| \pi_{\text{ref}}(\cdot \mid x) \right) \right]
$$

其中 $D_{\text{KL}}$ 是 token 级 KL 的期望：

$$
D_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}}) = \mathbb{E}_{y \sim \pi_\theta} \log \frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)}
$$

**等价于带惩罚的奖励最大化**：定义"最终奖励"

$$
R(x, y) = r_\phi(x, y) - \beta \log \frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)}
$$

目标变为 $\max_\theta \mathbb{E}_{y \sim \pi_\theta}[R(x,y)]$，可用 PPO 优化。

### 2.3 GAE 优势估计

PPO 需要优势函数 $A(s_t, a_t) = Q(s_t, a_t) - V(s_t)$。**广义优势估计（GAE）** 用 $\lambda$ 在 bias 与 variance 间权衡。

设 $\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t)$（TD 误差），GAE：

$$
\hat{A}_t^{\text{GAE}(\gamma, \lambda)} = \sum_{l=0}^{\infty} (\gamma \lambda)^l \delta_{t+l}
$$

- $\lambda = 0$：$\hat{A}_t = \delta_t$（1-step TD，高 bias 低 variance）；
- $\lambda = 1$：$\hat{A}_t = \sum_l \gamma^l \delta_{t+l}$（Monte-Carlo，无 bias 高 variance）；
- $\lambda \in (0, 1)$：折中，典型 $\lambda = 0.95$。

在 RLHF 中，token 序列是 episode，奖励在最后 token 给（或每 token 给 RM 分）。$\gamma$ 通常 1（finite horizon），$\lambda \approx 0.95$。

### 2.4 PPO Clipped Surrogate Objective

标准策略梯度目标 $\mathbb{E}[\hat{A} \log \pi_\theta]$ 更新步长不可控。PPO 用概率比 $r_t(\theta) = \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_{\text{old}}}(a_t \mid s_t)}$，并裁剪：

$$
\mathcal{L}^{\text{CLIP}}(\theta) = \mathbb{E}_t \left[ \min\left( r_t(\theta) \hat{A}_t, \; \text{clip}(r_t(\theta), 1-\epsilon, 1+\epsilon) \hat{A}_t \right) \right]
$$

- 当 $\hat{A}_t > 0$（好动作）：鼓励增大 $\pi_\theta$，但 $r_t$ 被上限 $1+\epsilon$ 裁剪，防过大步长；
- 当 $\hat{A}_t < 0$（坏动作）：鼓励减小 $\pi_\theta$，$r_t$ 被下限 $1-\epsilon$ 裁剪。

$\epsilon$ 典型 0.1~0.2。PPO 还常加 value loss 与 entropy bonus：

$$
\mathcal{L}_{\text{PPO}} = \mathcal{L}^{\text{CLIP}} - c_1 \mathcal{L}^{\text{VF}} + c_2 \mathcal{S}[\pi_\theta]
$$

其中 $\mathcal{L}^{\text{VF}} = (V_\psi(s) - \hat{R})^2$ 是价值函数损失，$\mathcal{S}$ 是熵奖励（鼓励探索）。

### 2.5 KL 惩罚的实现：per-token KL

实际计算 KL 时用 token 级求和（序列概率的 KL = 各 token 条件 KL 在 $\pi_\theta$ 下的期望）：

$$
\log \frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)} = \sum_{t=1}^{T} \log \frac{\pi_\theta(y_t \mid x, y_{<t})}{\pi_{\text{ref}}(y_t \mid x, y_{<t})}
$$

每个 token 的 KL 贡献作为该 token 的"惩罚奖励"加到 $r_\phi$ 上。工程上：rollout 时同时跑 reference 模型拿 logprob，差值即为 KL。

### 2.6 对齐税的数学解释

设预训练分布 $P_{\text{pre}}$，SFT 分布 $\pi_{\text{SFT}}$，RLHF 后 $\pi_\theta$。对齐税源于 $\pi_\theta$ 在"能力相关"分布上偏离 $P_{\text{pre}}$：

$$
\text{Capability drop} \propto D_{\text{KL}}(\pi_\theta \| P_{\text{pre}}) - D_{\text{KL}}(\pi_{\text{SFT}} \| P_{\text{pre}})
$$

KL 惩罚只约束 $\pi_\theta$ 接近 $\pi_{\text{SFT}}$，不约束接近 $P_{\text{pre}}$，若 $\pi_{\text{SFT}}$ 本已偏离 $P_{\text{pre}}$（SFT 数据少分布窄），$\pi_\theta$ 会继承并放大偏离。混合 SFT loss（在 PPO 目标加 $\alpha \mathcal{L}_{\text{SFT}}$）让模型定期"回访"预训练分布，缓解此问题。

---

## 三、代码实现

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

# ============================================================
# 1. SFT 损失：只在 assistant 部分计算
# ============================================================
def sft_loss(logits, labels, loss_mask):
    """
    logits: (B, T, V)
    labels: (B, T)
    loss_mask: (B, T)  1=assistant(算loss), 0=user(忽略)
    """
    shift_logits = logits[:, :-1, :]
    shift_labels = labels[:, 1:]
    shift_mask = loss_mask[:, 1:].float()
    # 逐 token 交叉熵
    ce = F.cross_entropy(
        shift_logits.reshape(-1, shift_logits.size(-1)),
        shift_labels.reshape(-1),
        reduction="none",
    ).view(shift_labels.size())
    loss = (ce * shift_mask).sum() / shift_mask.sum().clamp(min=1)
    return loss


# ============================================================
# 2. 奖励模型：pairwise Bradley-Terry loss
# ============================================================
class RewardModel(nn.Module):
    def __init__(self, backbone):  # backbone 是 SFT 模型(去掉 LM head)
        super().__init__()
        self.backbone = backbone
        self.head = nn.Linear(backbone.config.hidden_size, 1)

    def forward(self, input_ids, attention_mask):
        """返回每个样本的标量奖励(取最后一个 token 的 head 输出)"""
        hidden = self.backbone(input_ids, attention_mask).last_hidden_state
        # 取序列最后一个非 pad token
        last_idx = attention_mask.sum(dim=1) - 1
        reward = self.head(hidden[torch.arange(hidden.size(0)), last_idx])
        return reward  # (B,)

def reward_loss(rm, input_ids_w, mask_w, input_ids_l, mask_l):
    """Bradley-Terry pairwise loss"""
    r_w = rm(input_ids_w, mask_w)
    r_l = rm(input_ids_l, mask_l)
    return -F.logsigmoid(r_w - r_l).mean()


# ============================================================
# 3. PPO 优势估计(GAE)
# ============================================================
def compute_gae(rewards, values, gamma=1.0, lam=0.95):
    """
    rewards: (B, T)  每 token 奖励(最后 token 含 RM 分)
    values:  (B, T)  critic 估计
    return:  advantages (B, T), returns (B, T)
    """
    B, T = rewards.shape
    advantages = torch.zeros_like(rewards)
    last_gae = 0
    for t in reversed(range(T)):
        if t == T - 1:
            next_value = 0
        else:
            next_value = values[:, t+1]
        delta = rewards[:, t] + gamma * next_value - values[:, t]
        last_gae = delta + gamma * lam * last_gae
        advantages[:, t] = last_gae
    returns = advantages + values
    return advantages, returns


# ============================================================
# 4. PPO clipped loss (token 级)
# ============================================================
def ppo_loss(logprob_new, logprob_old, advantages, values_old, returns, epsilon=0.2,
             c_vf=0.5, c_ent=0.01):
    """
    logprob_new/old: (B, T)  新旧策略的 token logprob
    advantages: (B, T)        GAE 优势(已标准化)
    """
    ratio = (logprob_new - logprob_old).exp()
    surr1 = ratio * advantages
    surr2 = torch.clamp(ratio, 1 - epsilon, 1 + epsilon) * advantages
    policy_loss = -torch.min(surr1, surr2).mean()

    value_loss = ((values_old - returns) ** 2).mean()
    entropy = -(logprob_new.exp() * logprob_new).mean()  # 简化熵估计
    return policy_loss + c_vf * value_loss - c_ent * entropy


# ============================================================
# 5. KL 惩罚 reward 计算
# ============================================================
def kl_penalty_reward(logprob_actor, logprob_ref, rm_reward, beta, mask):
    """
    logprob_actor/ref: (B, T)  每token的logprob
    rm_reward: (B,)            RM 对整段的标量奖励(加在最后token)
    beta: KL 系数
    mask: (B, T)
    """
    kl_per_token = logprob_actor - logprob_ref        # (B, T)
    # 把 RM 标量奖励放在最后一个有效 token
    reward = torch.zeros_like(logprob_actor)
    last_idx = mask.sum(dim=1) - 1
    reward[torch.arange(reward.size(0)), last_idx] = rm_reward
    # KL 惩罚分摊到每个 token
    reward = reward - beta * kl_per_token * mask
    return reward


# ============================================================
# 6. RLHF-PPO 训练循环骨架(4模型)
# ============================================================
def rlhf_ppo_step(actor, critic, ref_model, rm, optimizer, prompts, beta=0.05):
    actor.train(); critic.train()
    # 1. Rollout: actor 生成回答
    with torch.no_grad():
        responses = actor.generate(prompts)
        # 同时拿 actor 与 ref 的 logprob
        logprob_old = get_logprob(actor, prompts, responses)
        logprob_ref = get_logprob(ref_model, prompts, responses)
        # RM 打分
        rm_reward = rm(concat(prompt, responses))

    # 2. KL 惩罚 reward
    mask = make_mask(responses)
    reward = kl_penalty_reward(logprob_old, logprob_ref, rm_reward, beta, mask)

    # 3. Critic 估价值, 算 GAE
    with torch.no_grad():
        values = critic(concat(prompt, responses))
    advantages, returns = compute_gae(reward, values)
    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

    # 4. PPO 多 epoch 更新
    for _ in range(ppo_epochs):
        logprob_new = get_logprob(actor, prompts, responses)
        values_new = critic(concat(prompt, responses))
        loss = ppo_loss(logprob_new, logprob_old, advantages,
                        values_new, returns)
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
        optimizer.step()
```

**代码讲解**：
- `sft_loss` 中 `loss_mask` 是关键：只在 assistant token 算 loss，避免模型学用户提问。
- `RewardModel` 取最后一个 token 的 hidden state 过 head，因为 RM 是"读完整个回答再打分"。
- `compute_gae` 是 GAE 的标准反向递推，$\gamma=1$ 适用 finite-horizon 序列。
- `ppo_loss` 的 ratio 用 logprob 差取 exp，避免数值问题。
- `kl_penalty_reward` 把 RM 标量奖励放在最后 token，KL 惩罚分摊到每 token。
- 四模型同时占显存，是 RLHF 的主要开销（actor+critic+ref+rm，约 4× SFT 显存）。

---

## 四、可视化说明

### 4.1 RLHF 三阶段流水

```
预训练LLM ──[指令数据]──> SFT模型 ──[偏好数据]──> RM ──[RL]──> 对齐模型
   │                       │                │              │
   续写能力              指令跟随          打分能力        偏好优化
   (base)               (chat格式)        (排序一致)      (helpful)
```

### 4.2 PPO 四模型数据流

```
prompt x ──> Actor(π_θ) ──生成──> response y
                │                     │
                │                     ├─> Reward Model ──> r_φ(x,y)
                │                     │
                │                     ├─> Reference(π_ref) ──> logprob_ref
                │                     │       (用于 KL)
                │                     │
                └─> Actor logprob_old │
                                      │
                Critic(V_ψ) <── (x,y) ──> values
                                      │
          reward = r_φ - β·log(π_θ/π_ref)  ──> GAE ──> 优势 Â
                                      │
              PPO clipped update:  Actor, Critic  (Reward/Reference 冻结)
```

### 4.3 PPO 裁剪函数

```
       policy_loss 项 (Â>0, 好动作)
       │
   +   │         /  ← 鼓励增大 π_θ
       │        /
       │       /
   ----┼------/--------- ratio r_t
       │     /
       │    /
       │   ───────  ← clip 上限 1+ε, 防过大步长
       │
       └─min(surr1, surr2)→ 实际梯度

  Â<0 时镜像: 鼓励减小 π_θ, clip 下限 1-ε
```

### 4.4 奖励 hacking 与 KL 惩罚的对抗

```
reward
   │
   │            RM reward ↑↑ (actor 学会骗 RM, 如冗长套话)
   │           /
   │          /           ← 实际质量 ↓
   │         /
   │  ......╱← KL 惩罚把 actor 拉回 ref
   │       /   (β 越大拉力越强)
   │  ____/
   │
   └──────────────────→ PPO steps
        有效对齐区 | reward hacking 区
        (β 适中)    (β 过小)
```

### 4.5 对齐税示意

```
            能力(代码/数学/知识)
            │
  预训练 ────●━━━━━━━━━━━━━━ (上限)
            │
  SFT ──────●━━━━━━━━━━ (略降, 分布窄)
            │
  RLHF ─────●━━━━━━━ (再降, 对齐税)
            │      ↑ 混合 SFT loss / 迭代RLHF 可缓解
            └──────→ 对齐度(helpful/honest/harmless)
```

---

## 五、常见问题与陷阱

1. **SFT 在 user token 上也算 loss**：模型会学着模仿用户提问，能力退化、人格混乱。必须用 `loss_mask` 只在 assistant 部分算 loss。

2. **RM 训练过拟合**：训练集准确率虚高但验证集下降。对策：早停（监控验证集）、正则、用与策略不同分布的验证集、多 RM 集成。

3. **RM 偏好长度（length bias）**：RM 倾向给长回答高分，actor 学会冗长。对策：RM 训练时去长度偏置（长度归一化或控制长度变量）、在 reward 中显式惩罚过长。

4. **KL 系数 $\beta$ 过小导致 reward hacking**：actor 偏离 SFT 输出乱码或套话骗 RM。监控 KL 值，超过阈值（如 10 nats）即增大 $\beta$；用自适应 KL。

5. **KL 系数 $\beta$ 过大导致对齐无效**：actor 被 KL 锁死在 SFT 附近，RLHF 无提升。$\beta$ 应从小开始（0.01），逐步调到 reward 提升与 KL 可控的平衡点。

6. **Critic 不准导致 advantage 噪声大**：critic 训练不充分时 $V$ 估计差，GAE 噪声大，PPO 不稳。对策：critic 用更大 LR、更多 epoch、预训练 critic。

7. **对齐税（能力下降）**：RLHF 后代码/数学能力降。对策：PPO 目标加 SFT loss（`L = L_PPO + α L_SFT`）、用能力数据训 RM、迭代 RLHF。

8. **四模型显存爆炸**：actor+critic+ref+rm 同显存，7B 模型需 ~28× 显存。对策：参考模型用 LoRA 共享、RM 离线打分（rollout 后释放）、用更小 RM、用 GAE 而非完整 critic（去掉 critic）。

9. **rollout 与更新分布不一致**：PPO 多 epoch 更新时 $\pi_\theta$ 已偏离 rollout 时的 $\pi_{\theta_{\text{old}}}$，ratio 失真。对策：限制 ppo_epochs（2~4）、early stop if KL(π_new, π_old) > threshold。

10. **偏好数据标注不一致**：不同标注者偏好不同（文化、风格），RM 学到噪声。对策：标注指南统一、多标注者投票、用 constitutional AI 自我一致。

---

## 六、实践练习

完成以下练习巩固所学内容：

1. **SFT 微调小模型**（🟢入门）：用 1000 条指令数据对 GPT-2 medium 做 SFT，正确实现 `loss_mask`。对比在 user 部分是否算 loss 的效果差异。

2. **训练奖励模型**（🟡进阶）：用 Anthropic HH-RLHF 数据集训练 RM，监控训练/验证准确率，实现早停。分析 RM 是否有长度偏置（按回答长度分组看准确率）。

3. **简化 PPO-RLHF**（🔴高级）：用小 GPT 实现 4 模型 PPO-RLHF，在 toy 偏好数据上训练。监控 reward、KL、生成质量。人为构造一个"长度偏置 RM"，复现 reward hacking，并用增大 $\beta$ 缓解。

4. **对齐税实验**（⚫专家）：在 GSM8K 上对比 SFT 模型 vs RLHF 后模型的准确率，验证对齐税。实现"PPO + SFT 联合 loss"方案，观察是否能恢复数学能力。写出实验报告，分析 reward 与能力的权衡曲线。

---

## 七、小结

本节核心要点：

- RLHF 三阶段：SFT（教指令格式）→ RM（学人类偏好打分）→ PPO（KL 约束下最大化奖励）。
- 奖励建模基于 Bradley-Terry 模型，pairwise loss $-\log\sigma(r_w - r_l)$，本质是 logistic 二分类。
- PPO 用四模型（actor/critic/reward/reference），KL 惩罚 $\beta D_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}})$ 防止偏离 SFT，GAE 估优势，clipped surrogate 目标稳定更新。
- RLAIF 与宪法 AI 用 AI 反馈替代人类标注，降低成本且原则可审计。
- 实践坑：对齐税（能力下降）、奖励 hacking（骗 RM）、KL 系数调参、RM 过拟合，靠混合 SFT loss、自适应 KL、RM 集成、迭代 RLHF 综合应对。

---

## 八、扩展阅读

- 📄 **论文**：[Training language models to follow instructions with human feedback (InstructGPT)](https://arxiv.org/abs/2203.02155) - RLHF 三阶段奠基工作。
- 📄 **论文**：[Proximal Policy Optimization Algorithms (PPO)](https://arxiv.org/abs/1707.06347) - PPO 原始论文。
- 📄 **论文**：[Constitutional AI: Harmlessness from AI Feedback (Anthropic)](https://arxiv.org/abs/2212.08073) - 宪法 AI 与 RLAIF。
- 📄 **论文**：[Learning to Summarize from human feedback (Stiennon et al.)](https://arxiv.org/abs/2009.01325) - 早期 RLHF 应用于摘要。
- 📄 **论文**：[GAE: High-Dimensional Continuous Control Using GAE](https://arxiv.org/abs/1506.02438) - GAE 优势估计。
- 📄 **论文**：[Direct Preference Optimization (DPO)](https://arxiv.org/abs/2305.18290) - 下一节主题，RLHF 的简化。
- 📄 **论文**：[Scaling Laws for Reward Model Overoptimization (Gao et al.)](https://arxiv.org/abs/2210.10760) - reward hacking 的 scaling law。
- 📄 **论文**：[LIMA: Less Is More for Alignment](https://arxiv.org/abs/2305.11206) - 1000 条高质量 SFT 数据即可对齐。
- 📄 **论文**：[Helpful and Harmless (Anthropic HH)](https://arxiv.org/abs/2204.05862) - 偏好数据集与对齐方法。
- 🔗 **资源**：[TRL (Transformer Reinforcement Learning)](https://github.com/huggingface/trl) - HuggingFace RLHF 框架。
- 🔗 **资源**：[DeepSpeed-Chat](https://github.com/microsoft/DeepSpeedExamples) - 一站式 RLHF 实现。
- ➡️ **下一节**：[DPO与直接对齐](./05-DPO与直接对齐.md)
