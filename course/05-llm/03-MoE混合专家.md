---
title: "MoE混合专家"
module: "llm"
stage: "advanced"
difficulty: "专家"
duration: "3小时"
prerequisites: ["分布式训练策略", "Transformer FFN结构", "Softmax与Top-k", "负载均衡概念"]
learning_objectives:
  - "理解稀疏MoE原理与条件计算思想，区分稠密与稀疏激活的FLOPs与显存差异"
  - "掌握Top-1/Top-2路由、噪声探索、softmax路由的机制与数值细节"
  - "推导负载均衡辅助损失(auxiliary loss)与容量因子、token dropping机制"
  - "理解专家并行(EP)与MoE结合的通信模式，分析Mixtral/DeepSeek-MoE/Switch架构差异"
  - "诊断MoE训练不稳定性与推理路由开销，掌握MoE量化的工程权衡"
status: "未开始"
created_at: "2026-08-08"
---

# MoE混合专家

> 难度：专家 | 时长：3小时 | 状态：未开始

## 学习目标

完成本课程后，你将能够：

1. 解释稀疏 MoE 如何用"条件计算"在不增加推理 FLOPs 的前提下扩大参数量；
2. 实现 Top-2 路由与负载均衡损失，并说明每项的作用；
3. 对比 Mixtral、DeepSeek-MoE、Switch Transformer 的架构与设计取舍；
4. 设计专家并行（EP）方案，分析其与 TP/DP/PP 的通信差异；
5. 诊断 MoE 训练不稳定与推理瓶颈，给出工程解决方案。

## 前置知识

- 分布式训练策略（见 `02-分布式训练策略.md`）
- Transformer 的 FFN 结构（`Linear → GELU → Linear`）
- Softmax、Top-k、交叉熵
- 负载均衡与多分类的基本概念

---

## 一、概念讲解

### 1.1 稠密 vs 稀疏：条件计算的思想

**稠密模型**：每个 token 经过每一层的所有参数。FLOPs 与参数量成正比，参数越多推理越慢。

**稀疏 MoE（Mixture of Experts）**：在 FFN 层引入多个"专家"（每个专家就是一个 FFN），用一个 **门控网络（gate/router）** 决定把每个 token 路由到 Top-k 个专家。这样**总参数量很大但单 token 激活的参数很少**，实现"参数量与计算量解耦"。

```
稠密 FFN:        token → [W1, W2] → 输出        (全部参数参与)

稀疏 MoE FFN:    token → gate → 选 Top-k 专家
                          │
                 ┌────────┼────────┬────────┐
                 E1       E2       E3  ...  EN
                 ↑        ↑
              被选中的 k 个专家计算, 其余休眠
```

**关键收益**：Mixtral 8x7B 总参数 47B，但单 token 只激活 ~13B（2 个专家），推理 FLOPs 接近 13B 稠密模型，质量却接近 47B 稠密模型。这是"用显存换质量"的 Pareto 改进。

**代价**：
- 显存要装下全部专家参数（47B），对显存压力大；
- 路由有通信开销（专家并行时 token 要跨卡路由）；
- 训练不稳定（负载不均、路由崩溃）；
- 推理时 batch 小则 GPU 利用率低（不同 token 走不同专家，难以并行）。

### 1.2 路由机制

**Gate 网络**：一个线性层 $W_g \in \mathbb{R}^{N \times d}$，把 token 表示 $x \in \mathbb{R}^d$ 映射到 $N$ 个 logit：

$$
g(x) = W_g x \in \mathbb{R}^{N}
$$

**Top-k 路由**：取 logit 最大的 k 个专家，用 softmax 归一化这 k 个作为权重：

$$
\text{gate}(x) = \text{softmax}(\text{Topk}(g(x), k))
$$

最终输出 = k 个专家输出的加权求和：

$$
y = \sum_{i \in \text{Topk}} p_i \cdot E_i(x)
$$

- **Top-1 路由**（Switch Transformer）：只选 1 个专家，最省计算，但表达力弱、易不均衡。
- **Top-2 路由**（Mixtral、GShard）：选 2 个，质量与计算平衡，是主流。
- **Top-k(k>2)**：质量略升但计算线性增长，少用。

**噪声探索（Noisy Top-K Gating）**：训练时给 logit 加高斯噪声 $\epsilon \sim \mathcal{N}(0, \sigma^2)$，鼓励探索不同专家，避免"赢者通吃"：

$$
g(x) = W_g x + \epsilon \odot \text{Softplus}(W_{\text{noise}} x)
$$

Shazeer et al. (2017) 的原始设计。现代实现中噪声常被简化为固定 $\sigma$ 的高斯。

### 1.3 负载均衡

MoE 训练最大痛点是**路由崩溃（routing collapse）**：gate 倾向把所有 token 路由到少数专家，其余专家收不到 token、得不到梯度、永远学不会，最终模型退化为只用几个专家的"小模型"。根本原因：早期被多选的专家学得快，gate 更倾向选它，正反馈导致崩溃。

**（1）辅助损失（Auxiliary Loss）**

强制每个专家收到的 token 比例均匀。设 batch 内 token 数 $T$，专家数 $N$。定义：

- $f_i = \frac{1}{T}\sum_t \mathbb{1}[i \in \text{Topk}(x_t)]$：专家 $i$ 被选中的 token 比例（硬计数）；
- $P_i = \frac{1}{T}\sum_t p_i(x_t)$：专家 $i$ 的平均门控概率（软平均）。

辅助损失（Switch / GShard 形式）：

$$
\mathcal{L}_{\text{aux}} = \alpha \cdot N \sum_{i=1}^{N} f_i \cdot P_i
$$

当负载完全均衡时 $f_i = P_i = 1/N$，$\mathcal{L}_{\text{aux}} = \alpha \cdot N \cdot N \cdot \frac{1}{N^2} = \alpha$ 取最小。$\alpha$ 是权重（典型 0.01）。

注意 $f_i$ 不可微（含 $\mathbb{1}$），但 $P_i$ 可微，二者乘积让梯度通过 $P_i$ 流回 gate。直观：$f_i P_i$ 在专家被频繁选中且概率高时变大，惩罚过载专家。

**（2）容量因子（Capacity Factor）与 Token Dropping**

每个专家每步有固定容量 $C = \text{capacity\_factor} \cdot \frac{T}{N}$。超过容量的 token 被 drop（直接传给下一层或用残差）。容量因子典型 1.0~1.5。

作用：硬性约束负载，防止某专家爆炸。代价：被 drop 的 token 损失信息。训练初期 drop 多，随负载均衡逐渐减少。

**（3）Expert Bias / Router z-loss**

- DeepSeek-MoE 在 gate 上加可学习 bias $b_i$，对冷门专家加正 bias 鼓励选择；
- z-loss 防止 gate logit 过大导致 softmax 饱和（与预训练 z-loss 同理）。

**（4）Auxiliary-Loss-Free 负载均衡**

DeepSeek-V3 提出"无辅助损失的负载均衡"：给每个专家一个可学习 bias 加到 logit，根据该专家当前负载动态调整 bias（负载高就降 bias），不需要 auxiliary loss，避免主损失被污染。

### 1.4 专家并行（Expert Parallelism, EP）

把 $N$ 个专家分布到 $E$ 张卡上（每卡 $N/E$ 个专家）。前向时：
1. 每个 token 在本地算 gate logit；
2. **All-to-All** 把 token 发到目标专家所在卡；
3. 专家计算；
4. **All-to-All** 把结果发回原卡；
5. 加权求和。

```
卡0(专家E1,E2)  卡1(专家E3,E4)  卡2(专家E5,E6)  卡3(专家E7,E8)
  token a,c       token b         token d         token e
   ↓ All-to-All: 按路由把 token 送到目标专家所在卡
  卡0: a,b,c      卡1: ...        卡2: ...        卡3: d,e
   ↓ 专家计算
   ↓ All-to-All: 把结果送回 token 原卡
  卡0: 合并 a,b,c 的结果
```

EP 通信是 **All-to-All**（每卡都向其他卡发数据），对网络要求高。通常 EP 与 DP 组合：DP 内做 EP，DP 间共享相同专家。

### 1.5 代表架构对比

| 架构 | 专家粒度 | 路由 | 共享专家 | 特点 |
|------|---------|------|---------|------|
| **Switch Transformer** | 粗（标准FFN） | Top-1 | 无 | 极致稀疏，省计算，质量略低 |
| **GShard** | 粗 | Top-2 | 无 | Top-2 主流起点 |
| **Mixtral 8x7B** | 粗（每专家≈0.9B FFN）| Top-2 | 无 | 8 专家，质量接近 Llama2 70B，推理 ≈13B |
| **DeepSeek-MoE** | **细粒度**（N大，每专家小）| Top-k | **有**（共享专家处理通用知识）| 细粒度提升专业化，共享专家稳基础 |
| **Qwen-MoE** | 细粒度 | Top-k | 有 | 类似 DeepSeek，细粒度+共享 |

**DeepSeek-MoE 的两大创新**：

1. **细粒度专家**：把 1 个大 FFN 拆成 $m$ 个小专家。同样激活参数量下，组合数 $\binom{N}{k}$ 指数级增加，专家分工更细。例：$N=64$ 选 8 个，比 $N=8$ 选 2 个组合丰富得多。
2. **共享专家（Shared Expert）**：除路由专家外，设 $K_s$ 个"永远激活"的共享专家，处理通用知识，路由专家只学专业化差异。共享专家不参与路由，每个 token 必经过。

$$
y = \underbrace{\sum_{j \in \text{shared}} E_j^{\text{shared}}(x)}_{\text{共享, 必激活}} + \underbrace{\sum_{i \in \text{Topk}} p_i E_i^{\text{routed}}(x)}_{\text{路由, 条件激活}}
$$

### 1.6 训练与推理的工程问题

**训练不稳定性**：
- 路由崩溃（见 1.3）；
- 辅助损失权重过大污染主损失；
- 容量因子过小导致大量 token drop，损失信号不足；
- MoE 层梯度方差大，需更小 LR 或更激进 grad clip。

**推理路由开销**：
- 单 batch 推理时，不同 token 走不同专家，GPU 利用率低；
- 专家并行时 All-to-All 通信在小 batch 下占比高；
- 解决：增大 batch（合并请求）、专家合并（小 MoE 把专家在内存层合并）、MoE 量化。

**MoE 量化**：专家权重量化到 int4/int8 可大幅省显存（Mixtral 8x7B 从 94GB→24GB）。难点是路由部分需保持高精度，否则路由错误放大；MoE 的稀疏性让某些专家很少被激活，可按激活频率做混合精度。

---

## 二、数学原理

### 2.1 路由 softmax 与 Top-k

设 token $x \in \mathbb{R}^d$，专家数 $N$，gate $W_g \in \mathbb{R}^{N \times d}$。logit：

$$
z = W_g x \in \mathbb{R}^{N}
$$

Top-k 集合 $\mathcal{S}_k = \text{Topk}(z, k)$，仅对 $\mathcal{S}_k$ 内做 softmax：

$$
p_i = \begin{cases}
\frac{\exp(z_i)}{\sum_{j \in \mathcal{S}_k} \exp(z_j)}, & i \in \mathcal{S}_k \\
0, & \text{otherwise}
\end{cases}
$$

注意：是**对 Top-k 内部**做 softmax 归一化（不是对全部 N 个），因此 $\sum_{i \in \mathcal{S}_k} p_i = 1$。这是 GShard/Mixtral 的标准做法；Switch (Top-1) 中 $p_i = 1$。

### 2.2 负载均衡损失推导

设 batch 内 $T$ 个 token，记 $f_i$ 为专家 $i$ 被选中的 token 比例（硬），$P_i$ 为平均门控概率（软）：

$$
f_i = \frac{1}{T}\sum_{t=1}^{T} \mathbb{1}\left[i \in \mathcal{S}_k(x_t)\right], \quad P_i = \frac{1}{T}\sum_{t=1}^{T} p_i(x_t)
$$

辅助损失：

$$
\mathcal{L}_{\text{aux}} = \alpha \cdot N \sum_{i=1}^{N} f_i P_i
$$

**为什么这个形式能促进均衡**：由 Cauchy-Schwarz 不等式，

$$
\sum_i f_i P_i \geq \frac{1}{N}\left(\sum_i \sqrt{f_i P_i}\right)^2
$$

但更直接的论证：在约束 $\sum_i f_i = k$（每 token 选 k 个）和 $\sum_i P_i \approx k$（概率和≈k）下，$\sum_i f_i P_i$ 在 $f_i = P_i = k/N$ 时由"凸性"取得最小值 $k^2/N$。乘以 $N$ 后为 $\alpha k^2$，是均衡时的最小值。任何偏离均衡都使 $\sum_i f_i P_i$ 变大（高负载专家的 $f_i, P_i$ 同步高，乘积放大）。

**梯度通路**：$f_i$ 含 $\mathbb{1}$ 不可微，但 $P_i$ 可微，乘积 $f_i P_i$ 的梯度通过 $P_i$ 流回 $W_g$：当专家 $i$ 过载（$f_i$ 大），梯度推 $P_i$ 下降，即降低其 logit，从而减少未来选择。

### 2.3 MoE FLOPs 分析

设稠密 FFN 计算量为 $F_{\text{dense}}$（每 token），MoE 共 $N$ 专家、Top-k。则：

- **激活 FLOPs**（单 token 实际计算）：

$$
F_{\text{active}} = k \cdot F_{\text{expert}} + F_{\text{gate}}
$$

其中 $F_{\text{gate}} = 2 d N$（一次矩阵乘 $W_g x$），$F_{\text{expert}}$ 为单个专家 FFN FLOPs。

- **总参数 FLOPs**（若全部激活）：

$$
F_{\text{total}} = N \cdot F_{\text{expert}} + F_{\text{gate}}
$$

稀疏比例 = $F_{\text{active}} / F_{\text{total}} \approx k/N$。Mixtral 8x7B：$k=2, N=8$，稀疏比例 1/4，激活 13B 等效 FLOPs。

### 2.4 容量与 token dropping

专家容量 $C = \text{cf} \cdot \frac{T \cdot k}{N}$（每专家每步能处理的最大 token 数，cf 为容量因子）。当某专家被路由的 token 数 $> C$，超出部分被 drop。期望 dropped 比例：

$$
\mathbb{E}[\text{drop\%}] \approx \Pr[\text{Poisson load} > C]
$$

负载越均衡 dropped 越少。cf=1.0 在均衡时几乎无 drop，cf=1.25 留 25% 余量应对波动。

### 2.5 DeepSeek 细粒度专家的组合学

粗粒度 $N=8, k=2$：组合数 $\binom{8}{2}=28$。
细粒度 $N=64, k=8$（每专家参数为粗的 1/8，激活参数量相同）：组合数 $\binom{64}{8} \approx 4.4 \times 10^9$。

组合数指数增长使细粒度专家能表达更细的专业化分工，是 DeepSeek-MoE 质量提升的数学根源。

---

## 三、代码实现

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

# ============================================================
# 1. 单个专家（标准 FFN）
# ============================================================
class ExpertFFN(nn.Module):
    def __init__(self, d, d_ff):
        super().__init__()
        self.w1 = nn.Linear(d, d_ff)
        self.w2 = nn.Linear(d_ff, d)

    def forward(self, x):                 # x: (..., d)
        return self.w2(F.silu(self.w1(x)))


# ============================================================
# 2. Top-2 路由 MoE 层（含负载均衡损失）
# ============================================================
class Top2MoE(nn.Module):
    def __init__(self, d, d_ff, num_experts=8, aux_loss_weight=0.01):
        super().__init__()
        self.num_experts = num_experts
        self.aux_loss_weight = aux_loss_weight
        self.experts = nn.ModuleList(
            [ExpertFFN(d, d_ff) for _ in range(num_experts)]
        )
        self.gate = nn.Linear(d, num_experts, bias=False)

    def forward(self, x):
        """
        x: (B, S, d)
        return: (out, aux_loss)
        """
        B, S, d = x.shape
        x_flat = x.view(-1, d)                  # (T, d), T=B*S
        T = x_flat.size(0)

        # --- gate ---
        logits = self.gate(x_flat)              # (T, N)
        # Top-2
        topk_vals, topk_idx = logits.topk(2, dim=-1)   # (T, 2)
        # 对 Top-2 内部做 softmax
        probs = F.softmax(topk_vals, dim=-1)    # (T, 2)

        # --- 负载均衡统计 ---
        with torch.no_grad():
            # f_i: 每专家被选中的 token 数(硬, 含 Top-1 与 Top-2)
            mask = F.one_hot(topk_idx, self.num_experts).sum(dim=1)  # (T, N)
            f = mask.float().mean(dim=0)         # (N,)
        # P_i: 平均门控概率(软)
        P_full = F.softmax(logits, dim=-1)       # 对全部 N 做 softmax 用于统计
        # 注意: 统计用 full softmax, 实际加权用 Top-2 内部 softmax
        P = P_full.mean(dim=0)                   # (N,)
        aux_loss = self.aux_loss_weight * self.num_experts * (f * P).sum()

        # --- 分发到专家计算 ---
        out = torch.zeros_like(x_flat)
        for k in range(2):
            idx_k = topk_idx[:, k]               # (T,) 第 k 个选择
            prob_k = probs[:, k:k+1]             # (T, 1)
            for e in range(self.num_experts):
                tok_mask = (idx_k == e)
                if tok_mask.any():
                    x_e = x_flat[tok_mask]       # (T_e, d)
                    y_e = self.experts[e](x_e)
                    out[tok_mask] += prob_k[tok_mask] * y_e

        return out.view(B, S, d), aux_loss


# ============================================================
# 3. DeepSeek-MoE：细粒度 + 共享专家
# ============================================================
class DeepSeekMoE(nn.Module):
    def __init__(self, d, d_ff, num_routed=64, num_shared=2, k=8):
        super().__init__()
        self.k = k
        self.num_routed = num_routed
        # 路由专家：细粒度(每个 d_ff 更小)
        d_ff_small = d_ff // (num_routed // 8)
        self.routed = nn.ModuleList(
            [ExpertFFN(d, d_ff_small) for _ in range(num_routed)]
        )
        # 共享专家：永远激活
        self.shared = nn.ModuleList(
            [ExpertFFN(d, d_ff_small) for _ in range(num_shared)]
        )
        self.gate = nn.Linear(d, num_routed, bias=False)

    def forward(self, x):
        B, S, d = x.shape
        x_flat = x.view(-1, d)

        # 共享专家: 每个 token 必经过
        shared_out = sum(e(x_flat) for e in self.shared)   # (T, d)

        # 路由专家 Top-k
        logits = self.gate(x_flat)
        topk_vals, topk_idx = logits.topk(self.k, dim=-1)
        probs = F.softmax(topk_vals, dim=-1)

        routed_out = torch.zeros_like(x_flat)
        for k in range(self.k):
            idx_k = topk_idx[:, k]
            prob_k = probs[:, k:k+1]
            for e in range(self.num_routed):
                m = (idx_k == e)
                if m.any():
                    routed_out[m] += prob_k[m] * self.routed[e](x_flat[m])

        out = shared_out + routed_out
        return out.view(B, S, d), torch.tensor(0.0)  # 省略 aux


# ============================================================
# 4. 容量因子与 token dropping
# ============================================================
def route_with_capacity(x_flat, gate, num_experts, k, capacity_factor=1.25):
    """带容量限制的路由，超容量的 token 被 drop(传残差)"""
    T = x_flat.size(0)
    capacity = int(capacity_factor * T * k / num_experts)
    logits = gate(x_flat)
    topk_vals, topk_idx = logits.topk(k, dim=-1)
    probs = F.softmax(topk_vals, dim=-1)

    # 每专家计数
    expert_count = torch.zeros(num_experts, dtype=torch.long, device=x_flat.device)
    keep_mask = torch.zeros(T, k, dtype=torch.bool, device=x_flat.device)
    for t in range(T):
        for kk in range(k):
            e = topk_idx[t, kk].item()
            if expert_count[e] < capacity:
                keep_mask[t, kk] = True
                expert_count[e] += 1
    # 未 keep 的 token 该路由被丢弃(实际工程用 vectorized 实现)
    return topk_idx, probs, keep_mask
```

**代码讲解**：
- `Top2MoE` 用 Python 循环示意，工程实现用 `torch.scatter`/分组 GEMM（如 Megatron/DeepSpeed-MoE）大幅加速。
- 负载均衡损失中 `f` 用 `no_grad`（硬计数不可微），`P` 可微提供梯度。
- `DeepSeekMoE` 中共享专家对所有 token 求和后再加路由输出，结构上保证通用知识不被路由专家"遗忘"。
- `route_with_capacity` 示意容量限制，工程实现需向量化避免 Python 循环。

---

## 四、可视化说明

### 4.1 稠密 vs 稀疏 MoE 的参数-计算关系

```
                 参数量(显存)          单token FLOPs
稠密 70B:    ████████████████      ████████████████   (1:1)
MoE 8x7B:    ████████████████(47B) ████(13B激活)        (参数>>FLOPs)
Switch(Top1):████████████████████  ██(更少)              (极致稀疏)

→ MoE 用"显存换质量": 同 FLOPs 下质量更高, 同质量下推理更快
```

### 4.2 Top-2 路由数据流

```
token x → gate(W_g x) → logits [e1:2.1, e2:0.5, e3:1.8, ..., e8:0.3]
                              │
                         Top-2: e1, e3
                              │
                    softmax([2.1, 1.8]) = [0.55, 0.45]
                              │
              ┌───────────────┴───────────────┐
              E1(x)*0.55                       E3(x)*0.45
              └───────────────┬───────────────┘
                              y = 0.55*E1(x) + 0.45*E3(x)
```

### 4.3 路由崩溃现象

```
训练初期(均衡):            训练后期(崩溃):
  E1 ████ 12%               E1 ████████████ 60%  ← 涌入
  E2 ████ 13%               E2 ██ 8%
  E3 ████ 12%               E3 █ 4%               ← 饿死
  E4 ████ 13%               E4 █ 3%
  ...                       ...                   其余专家收不到 token
  E8 ████ 12%               E8 █ 2%

辅助损失 + 容量因子 + bias 调整 → 抑制崩溃
```

### 4.4 专家并行的 All-to-All 通信

```
DP组内4卡, 每卡2专家, token分布不均:

卡0(E1,E2): tokens=[a,b,c,d]   路由后: a→E1, b→E5, c→E3, d→E1
卡1(E3,E4): tokens=[e,f,g]     路由后: e→E3, f→E8, g→E4
卡2(E5,E6): tokens=[h,i]       路由后: h→E5, i→E2
卡3(E7,E8): tokens=[j,k,l]     路由后: j→E7, k→E8, l→E6

All-to-All 第1次(发token到专家卡):
  卡0→卡2:b  卡0→卡1:c
  卡1→卡3:f  卡2→卡0:i  ...
  各卡收到自己专家要处理的token

专家计算后 All-to-All 第2次(发结果回原卡) → 加权求和
```

### 4.5 DeepSeek-MoE 结构

```
                token x
                   │
       ┌───────────┴───────────┐
   共享专家(必激活)        路由专家(Top-k)
   S1(x) S2(x)           gate → Top-8 of 64
       │                      │
       │          ┌─E3─E17─E22─...─E58─┐ (8个被选中)
       │          └────────────────────┘
       │                      │
       └──────────┬───────────┘
              y = Σshared + Σrouted(加权)
```

---

## 五、常见问题与陷阱

1. **路由崩溃**：表现为某几个专家占用率持续 >50%，其余接近 0。检查辅助损失是否生效（$\alpha$ 太小不起作用，太大污染主损失，典型 0.01）；加容量因子硬约束；尝试 expert bias 或 auxiliary-loss-free 方案。

2. **辅助损失权重 $\alpha$ 调错**：$\alpha$ 过大（如 0.1）会强行均衡但损害模型质量（gate 被迫均匀选择，失去专业化）；过小（如 1e-5）负载均衡失效。需监控 $f_i$ 分布动态调整。

3. **容量因子过小导致大量 token drop**：cf=1.0 在负载波动时 drop 率高，损失信号丢失。建议 cf=1.25~1.5，并监控 drop 率 <5%。

4. **MoE 层 LR 与稠密层相同**：MoE 层梯度方差大（不同专家收到不同 token），易不稳。常对 MoE 层用更小 LR 或单独 grad clip。

5. **小 batch 推理 GPU 利用率低**：单请求时每专家只处理少数 token，GEMM 效率低。需 batch 合并（vLLM 等框架的 continuous batching）、或对低频专家做合并。

6. **细粒度专家数过多导致 gate 显存/计算增加**：$N=64$ 时 gate 是 $d \times 64$ 矩阵，相对 FFN 仍小，但路由的 Top-k + scatter 开销随 $N$ 增长。需平衡 $N$ 与 $k$。

7. **共享专家数量不当**：共享专家太多则失去稀疏性（接近稠密），太少则通用知识不足。DeepSeek 实践中 $K_s=2$ 左右。

8. **MoE 量化时路由精度不足**：gate 的 logit 差异很小（如 0.1），量化到 int8 后路由可能翻转，导致质量骤降。gate 应保持 fp16/bf16，仅专家权重量化。

9. **专家并行 All-to-All 成为瓶颈**：小 batch 时 All-to-All 通信占比高。增大 batch、用 RDMA/IB 高速互联、或 EP+DP 混合（DP 内 EP，跨 DP 复制专家）。

10. **评估 MoE 时只看总参数量**：MoE 的"47B"是总参数，质量应与"激活参数等效的稠密模型"对比（Mixtral 应比 13B 稠密，不是比 47B 稠密）。

---

## 六、实践练习

完成以下练习巩固所学内容：

1. **实现 Top-2 MoE 层并验证**（🟢入门）：用上面代码在小 GPT 上加一个 MoE 层，对比稠密 FFN 的参数量、FLOPs、质量（验证集 loss）。监控 $f_i$ 分布。

2. **负载均衡消融**（🟡进阶）：分别用 (a) 无辅助损失、(b) $\alpha=0.01$、(c) 容量因子=1.25、(d) expert bias 四种方案训练，对比 $f_i$ 演化曲线与路由崩溃时间。写出分析报告。

3. **DeepSeek 细粒度 vs 粗粒度**（🔴高级）：固定激活参数量，对比 $N=8,k=2$ 粗粒度 vs $N=64,k=8$ 细粒度（含 2 个共享专家）的质量与训练稳定性，验证组合数假设。

4. **MoE 推理 batching 优化**（⚫专家）：实现一个简易 MoE 推理服务，对比单请求 vs continuous batching 下的 GPU 利用率与吞吐，分析 All-to-All 通信占比随 batch 的变化。尝试 int4 量化专家并保持 gate fp16，报告质量损失。

---

## 七、小结

本节核心要点：

- MoE 通过条件计算把"参数量"与"激活 FLOPs"解耦，用显存换质量，Mixtral 8x7B 以 13B 的推理成本逼近 70B 稠密质量。
- 路由用 gate 的 Top-k + 内部 softmax，Top-2 是质量与计算的主流平衡；噪声探索避免赢者通吃。
- 负载均衡是 MoE 训练核心：辅助损失 $\alpha N \sum f_i P_i$、容量因子 + token dropping、expert bias、auxiliary-loss-free 等手段抑制路由崩溃。
- 专家并行（EP）用 All-to-All 跨卡路由 token，与 DP 组合；通信对小 batch 敏感。
- DeepSeek-MoE 的细粒度专家（组合数指数增长）+ 共享专家（稳通用知识）是质量提升的关键设计。

---

## 八、扩展阅读

- 📄 **论文**：[Outrageously Large Neural Networks: The Sparsely-Gated MoE Layer (Shazeer et al., 2017)](https://arxiv.org/abs/1701.06538) - MoE 与 noisy Top-K gating 起源。
- 📄 **论文**：[Switch Transformer (Fedus et al.)](https://arxiv.org/abs/2101.03961) - Top-1 路由 + 容量因子 + 大规模训练。
- 📄 **论文**：[GShard: Scaling Giant Models with Conditional Computation](https://arxiv.org/abs/2006.16668) - Top-2 路由 + 专家并行。
- 📄 **论文**：[Mixtral of Experts (Mistral AI)](https://arxiv.org/abs/2401.04088) - 8x7B 开源 MoE 标杆。
- 📄 **论文**：[DeepSeek-MoE: Towards Ultimate Expert Specialization](https://arxiv.org/abs/2401.06066) - 细粒度专家 + 共享专家。
- 📄 **论文**：[DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437) - auxiliary-loss-free 负载均衡。
- 📄 **论文**：[ST-MoE: Designing Stable and Transferable Sparse Expert Models](https://arxiv.org/abs/2202.08906) - MoE 训练稳定性与微调。
- 📄 **论文**：[Unified Scaling Laws for Routed Language Models (Clark et al.)](https://arxiv.org/abs/2202.01166) - MoE 的 scaling law。
- 🔗 **资源**：[DeepSpeed-MoE](https://github.com/microsoft/DeepSpeed) - MoE 训练框架。
- 🔗 **资源**：[vLLM MoE 支持](https://docs.vllm.ai/) - MoE 推理优化。
- ➡️ **下一节**：[对齐技术RLHF](./04-对齐技术RLHF.md)
