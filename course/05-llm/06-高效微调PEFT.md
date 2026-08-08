---
title: "高效微调 PEFT"
module: "llm"
stage: "advanced"
difficulty: "高级"
duration: "3.5小时"
prerequisites: ["Transformer架构", "自注意力机制", "反向传播与梯度下降", "低秩矩阵分解(SVD)", "模型量化基础", "PyTorch训练流程"]
learning_objectives:
  - "理解全参微调的显存/存储成本与灾难性遗忘问题，掌握 PEFT 的核心动机"
  - "深入掌握 LoRA 的低秩假设、初始化策略、缩放因子 α/r 与目标模块选择的工程权衡"
  - "掌握 QLoRA 的 NF4 量化、双量化与分页优化器原理及完整训练流程"
  - "区分 Adapter、Prefix-Tuning、P-Tuning v2、PiSSA、DoRA 等方法的机理与适用场景"
  - "推导 LoRA 低秩分解与 SVD 的关系、LoRA 梯度更新公式，并能实现多 LoRA 合并与切换"
status: "未开始"
created_at: "2026-08-08"
---

# 高效微调 PEFT

> 难度：高级 | 时长：3.5小时 | 状态：未开始

## 学习目标

完成本课程后，你将能够：

1. 量化分析全参微调的显存与存储成本，解释灾难性遗忘的成因及缓解手段；
2. 从数学上推导 LoRA 低秩分解的有效性，解释初始化（B=0、A 高斯）与缩放 α/r 的作用；
3. 阐述 QLoRA 的 NF4 量化、双量化与分页优化器三大组件，并描述其训练流程；
4. 对比 Adapter、Prefix-Tuning、P-Tuning v2、PiSSA、DoRA 的结构与权衡，做出方法选型；
5. 实现 LoRA 前向/反向传播、LoRA 合并与多 LoRA 切换（switch/merge）的代码。

## 前置知识

- Transformer 架构与多头自注意力（详见 `03-advanced/transformer`）
- 反向传播、链式法则与 AdamW 优化器
- 线性代数：矩阵乘法、秩、SVD 分解
- 模型量化基础（详见 `04-engineering/optimization/01-模型量化`）
- PyTorch 模型定义与训练流程

---

## 一、概念讲解

参数高效微调（Parameter-Efficient Fine-Tuning, **PEFT**）是指在冻结预训练模型大部分参数的前提下，仅引入少量可训练参数来适配下游任务的方法族。其核心动机来自全参微调的三重困境：**存储成本、显存压力、灾难性遗忘**。

### 1.1 全参微调的困境

**（1）存储与分发成本**

以 Llama-2-70B 为例，全参微调需要为每个下游任务保存一份完整的权重差量（weight delta）。70B 参数以 bf16 存储约 140 GB；若服务 100 个下游任务，需存储 14 TB 的差异化权重，分发与版本管理成本极高。相比之下，LoRA 通常只训练原参数量的 0.1%~1%，单任务增量仅几十 MB。

**（2）显存压力**

全参微调不仅要存放模型权重，还需存放优化器状态与梯度。以混合精度训练 + AdamW 为例，每个参数的显存占用为：

| 组成 | 精度 | 字节/参数 |
|------|------|----------|
| 权重（fp16 主拷贝） | fp16 | 2 |
| 梯度 | fp16 | 2 |
| 优化器一阶矩 $\hat{m}$ | fp32 | 4 |
| 优化器二阶矩 $\hat{v}$ | fp32 | 4 |
| 主权重（fp32 master） | fp32 | 4 |
| **合计** | — | **16** |

70B 模型全参微调仅"权重+优化器"就需要约 1120 GB 显存，远超单卡容量。即便使用 ZeRO-3 / FSDP 分片，多卡集群成本依然高昂。

**（3）灾难性遗忘（Catastrophic Forgetting）**

全参微调在更新全部参数时，容易破坏预训练阶段习得的通用知识，使模型在小规模下游数据上"过拟合"到窄分布。表现为：微调后通用能力下降、跨任务泛化变差。PEFT 通过冻结主干、仅训练低秩增量，天然对主干形成"正则约束"，缓解遗忘。

### 1.2 LoRA：低秩适配

**LoRA（Low-Rank Adaptation）** 是目前最主流的 PEFT 方法。其核心假设是：**预训练权重在适配下游任务时的"权重更新量"具有低秩结构**，即 $\Delta W$ 可以被低秩矩阵分解逼近。

给定预训练权重 $W_0 \in \mathbb{R}^{d \times k}$，LoRA 将更新量约束为两个小矩阵的乘积：

$$
W = W_0 + \Delta W = W_0 + B A, \quad B \in \mathbb{R}^{d \times r},\ A \in \mathbb{R}^{r \times k},\ r \ll \min(d, k)
$$

其中 $W_0$ 冻结不训练，仅 $B$、$A$ 可训练。参数量从 $d \times k$ 降为 $r \times (d + k)$。例如 $d=k=4096$、$r=8$ 时，原始参数 16.7M，LoRA 参数仅 65K，压缩约 256 倍。

**关键设计要点**：

- **目标模块**：默认作用于注意力投影 $W_q, W_v$；实践中扩展到 $W_q, W_k, W_v, W_o$ 甚至 FFN 的 $W_{up}, W_{down}$ 效果更佳，但参数量上升。
- **缩放因子**：前向计算为 $h = W_0 x + \frac{\alpha}{r} B A x$，其中 $\alpha$ 为缩放超参。$\alpha/r$ 使得切换不同秩 $r$ 时学习率无需重新调参（经验上 $\alpha = 2r$ 常用）。
- **初始化**：$B \sim \mathcal{N}(0, \sigma^2)$（高斯），$A = 0$（零矩阵）。保证训练初始时 $\Delta W = BA = 0$，模型输出与原模型完全一致，避免破坏预训练分布。
- **推理零开销**：训练完成后可将 $BA$ 合并回 $W_0$（$W_{\text{merged}} = W_0 + BA$），推理时无额外计算。

### 1.3 LoRA 为何有效：低秩假设的实证与理论

LoRA 的有效性建立在"权重更新的本征秩低"这一经验观察上。Aghajanyan 等人（2020）发现，在预训练模型适配下游任务时，权重更新的本征维度（intrinsic dimension）远小于参数空间维度。Hu 等人（LoRA 原论文）进一步在 GPT-3 175B 上验证：即便 $r=1$ 或 $r=2$，对 $W_q$ 单独施加 LoRA 也能在许多任务上接近全参微调效果。

直觉解释：预训练模型已具备完成任务的"能力"，微调只是"激活/重路由"这些能力，因此所需的信息变化量远小于完整参数空间。这类似于在低维流形上做搜索。

### 1.4 QLoRA：量化基础上的 LoRA

**QLoRA（Quantized LoRA）** 由 Dettmers 等人（2023）提出，将 4-bit 量化与 LoRA 结合，使 65B 模型可在单张 48GB GPU 上微调。其三大组件：

**（1）NF4（NormalFloat 4-bit）量化**

NF4 是为正态分布权重优化的信息论最优 4-bit 数据类型。预训练权重通常服从均值 0 的正态分布，NF4 将正态分布的分位点映射到 16 个等概率的 4-bit 值上，消除量化误差中的"分布失配"。相比均匀 INT4，NF4 在相同比特下量化误差更小。

**（2）双量化（Double Quantization）**

量化的缩放因子（scale）本身也要存储。双量化把"第一级量化常数"再做一次 8-bit 量化，平均每参数节省 0.37 bit，对 65B 模型约节省 3.6 GB 显存。

**（3）分页优化器（Paged Optimizer）**

利用 NVIDIA 统一内存（Unified Memory）机制，将优化器状态在 GPU 显存与 CPU 内存之间按需分页换入换出，避免显存峰值溢出（OOM）。

**训练流程**：冻结的 $W_0$ 以 NF4 存储 → 前向时反量化为 bf16 参与计算 → 反向传播计算 $A, B$ 的梯度（用 bf16） → 优化器更新 $A, B$（状态存于分页内存）。注意：**梯度不回传到量化权重**，仅更新 LoRA 参数。

### 1.5 Adapter：瓶颈结构

**Adapter** 由 Houlsby 等人（2019）提出，在 Transformer 每层内部插入小型瓶颈网络：

$$
h \leftarrow h + f(h), \quad f(x) = W_{\text{up}}\, \sigma(W_{\text{down}}\, x)
$$

其中 $W_{\text{down}} \in \mathbb{R}^{r \times d}$ 先降维到 $r$，经非线性 $\sigma$（通常 GELU）后再由 $W_{\text{up}} \in \mathbb{R}^{d \times r}$ 升维回 $d$。残差连接保证初始时 $f \approx 0$ 不破坏主干。

**串联 vs 并行**：
- 串联 Adapter（原版）：插在注意力与 FFN 之间，顺序执行，增加推理延迟。
- 并行 Adapter（Parallel Adapter）：与主干并行计算，可融合、延迟更低，但部分任务效果略逊。

Adapter 的缺点是**推理时引入额外计算与延迟**，不如 LoRA 可合并。

### 1.6 Prefix-Tuning 与 P-Tuning v2

**Prefix-Tuning**（Li & Liang, 2021）在注意力键值前拼接若干可训练的"前缀 token"：

$$
K' = [P_K;\ K], \quad V' = [P_V;\ V]
$$

其中 $P_K, P_V \in \mathbb{R}^{L_p \times d}$ 为可训练前缀（$L_p$ 为前缀长度，如 10~100）。前缀参与注意力计算但不对应真实 token，相当于在每层注入"虚拟上下文"。为稳定训练，前缀参数常经 MLP 重参数化。

**P-Tuning v2**（Liu et al., 2022）将前缀推广到**每一层**（深度提示，deep prompt），并去除重参数化，发现对小模型与困难任务（如序列标注）效果显著优于只在输入层加 prefix 的 P-Tuning v1。

Prefix 类方法的优点是**完全不改动模型权重**，缺点是前缀占用 KV Cache 位置、会挤占有效上下文长度，且长前缀可能影响注意力分布。

### 1.7 PiSSA：主成分初始化的 LoRA

标准 LoRA 用 $A=0, B=$ 高斯初始化，前期 $\Delta W$ 偏小且方向随机。**PiSSA**（Meng et al., 2024）对 $W_0$ 做 SVD 分解，取前 $r$ 个主成分作为 LoRA 初始化：

$$
W_0 \approx U_r \Sigma_r V_r^\top + U_{\text{tail}}\Sigma_{\text{tail}} V_{\text{tail}}^\top
$$

令 $B = U_r \Sigma_r^{1/2}$，$A = \Sigma_r^{1/2} V_r^\top$，将"残差" $W_0 - BA$ 冻结作为新的 $W_0'$。这样可训练部分一开始就承载了 $W_0$ 的主要能量，更新更高效，相同步数下效果常优于随机初始化的 LoRA。代价是需要对每层做一次 SVD（一次性成本）。

### 1.8 DoRA：权重分解的 LoRA

**DoRA（Weight-Decomposed Low-Rank Adaptation）**（Liu et al., 2024）将权重分解为**幅度（magnitude）**与**方向（direction）**：

$$
W = m \cdot \frac{V}{\|V\|_{\text{col}}}
$$

其中 $m \in \mathbb{R}^{d}$ 为每列的幅度向量（可训练，参数少），$V$ 为方向矩阵（用 LoRA 更新）。DoRA 模仿全参微调中"幅度与方向可独立变化"的特性，相比 LoRA 在相同参数量下效果更优，尤其在小 $r$ 时增益明显。

### 1.9 LoRA 合并与多 LoRA 切换

**合并（merge）**：训练后将增量固化到主干：

$$
W_{\text{merged}} = W_0 + \frac{\alpha}{r} BA
$$

合并后推理与原模型完全等价，无额外开销。

**多 LoRA 切换**：为不同任务训练各自的 LoRA（$A_t, B_t$），推理时按任务加载对应增量。由于 $W_0$ 共享，切换只需替换 $A, B$（几十 MB），无需重载 100+GB 主干。vLLM、S-LoRA 等系统支持多 LoRA 热切换与批量服务，实现"一模型多能力"的高效部署。

### 1.10 方法选型对比

| 方法 | 可训练参数量 | 效果（相对全参微调） | 推理额外开销 | 显存节省 | 适用场景 |
|------|------------|-------------------|------------|---------|---------|
| 全参微调 | 100% | 基准 | 无 | 无 | 算力充足、追求上限 |
| LoRA | 0.1%~1% | ~95%~99% | 可合并→0 | 中 | 通用首选 |
| QLoRA | 0.1%~1% | ~93%~98% | 量化反量化 | 极大 | 单卡大模型微调 |
| Adapter | 0.5%~5% | ~95% | 有（瓶颈网络） | 中 | 多任务共享主干 |
| Prefix-Tuning v2 | 0.1%~3% | ~90%~95% | 占 KV 位置 | 中 | 生成、不改权重 |
| PiSSA | 同 LoRA | 略优于 LoRA | 可合并→0 | 中 | 想要 LoRA 更快收敛 |
| DoRA | 同 LoRA + 幅度 | 优于 LoRA | 可合并→0 | 中 | 小 r 追求高效果 |

---

## 二、数学原理

### 2.1 低秩分解与 SVD 的关系

LoRA 的低秩假设可从 SVD 角度理解。对任意矩阵 $W \in \mathbb{R}^{d \times k}$，其 SVD 为：

$$
W = U \Sigma V^\top = \sum_{i=1}^{\min(d,k)} \sigma_i u_i v_i^\top
$$

其中 $\sigma_1 \geq \sigma_2 \geq \dots \geq 0$ 为奇异值。Eckart-Young 定理指出，截断到前 $r$ 个奇异值的秩-$r$ 近似是所有秩-$r$ 矩阵中对 $W$ 的最优（Frobenius 范数意义下）逼近：

$$
W_r = \arg\min_{\text{rank}(M) \le r} \|W - M\|_F = U_r \Sigma_r V_r^\top
$$

LoRA 假设 $\Delta W$ 的有效秩 $\le r$，故存在 $B \in \mathbb{R}^{d \times r}, A \in \mathbb{R}^{r \times k}$ 使 $\Delta W \approx BA$。注意 LoRA 训练不显式做 SVD，而是让 $B, A$ 通过梯度下降学到低秩逼近，$BA$ 的秩 $\le r$ 自动满足约束。

**参数量分析**：$W$ 有 $dk$ 个参数，$BA$ 有 $r(d+k)$ 个。当 $r \ll \min(d,k)$ 时压缩比约为 $r(d+k)/(dk) \approx r/\min(d,k)$。

### 2.2 LoRA 前向与梯度推导

设某层输入为 $x \in \mathbb{R}^{k \times 1}$（单样本），前向为：

$$
h = W_0 x + \frac{\alpha}{r} B A x
$$

令 $s = \frac{\alpha}{r}$，$u = A x \in \mathbb{R}^{r}$，则 $h = W_0 x + s \cdot B u$。

设损失为 $\mathcal{L}$，上游梯度为 $\frac{\partial \mathcal{L}}{\partial h} = g \in \mathbb{R}^{d}$。由链式法则：

**对 $B$ 的梯度**：

$$
\frac{\partial \mathcal{L}}{\partial B} = g \cdot \frac{\partial h}{\partial B} = g \cdot (s \cdot u)^\top = s \cdot g \, u^\top \in \mathbb{R}^{d \times r}
$$

**对 $A$ 的梯度**：

$$
\frac{\partial \mathcal{L}}{\partial A} = (s \cdot B^\top g) \cdot x^\top \in \mathbb{R}^{r \times k}
$$

推导细节：$h$ 对 $A$ 的依赖经由 $u = Ax$，故

$$
\frac{\partial \mathcal{L}}{\partial u} = s \cdot B^\top g, \quad \frac{\partial \mathcal{L}}{\partial A} = \frac{\partial \mathcal{L}}{\partial u} \cdot x^\top = s \cdot B^\top g \, x^\top
$$

**关键观察**：

1. 梯度计算只需 $g, u, x, B^\top g$，不涉及 $W_0$（$W_0$ 冻结，无需其梯度）。
2. $W_0$ 的梯度形式上为 $\frac{\partial \mathcal{L}}{\partial W_0} = g x^\top$，但因冻结不更新——这正是显存节省的来源（无需存 $W_0$ 的优化器状态）。
3. 反向传播时 $W_0 x$ 项仍需计算以传梯度给 $x$：$\frac{\partial \mathcal{L}}{\partial x} = W_0^\top g + s \cdot A^\top B^\top g$。

### 2.3 初始化的数学意义

LoRA 初始化 $A = 0, B \sim \mathcal{N}(0, \sigma^2)$：

- 初始 $\Delta W = BA = 0$，模型输出 = 原模型输出，**训练从预训练分布出发**，无破坏。
- 但 $\frac{\partial \mathcal{L}}{\partial B} = s \cdot g \, u^\top$，而 $u = Ax = 0$，故第一步 $B$ 的梯度为 0；只有 $A$ 的梯度 $\frac{\partial \mathcal{L}}{\partial A} = s \cdot B^\top g \, x^\top \neq 0$（因 $B$ 非零）。
- 因此 **$A$ 先动、$B$ 随后跟进**，保证更新平滑启动。若 $A, B$ 均初始化为 0，则梯度恒为 0，训练无法启动（死锁）。

### 2.4 缩放因子 $\alpha/r$ 的作用

引入 $s = \alpha/r$ 后，更新 $\Delta W = s \cdot BA$。当改变 $r$ 时，若保持 $\alpha$ 不变，则 $s$ 自动按 $1/r$ 调整，使 $BA$ 的"有效幅度"与 $r$ 解耦。经验上 $\alpha$ 选为 $r$ 的 1~2 倍（如 $\alpha = 2r$）即可，避免为每个 $r$ 重新搜索学习率。

更严格地，若 $B, A$ 元素方差为 $\sigma^2$，则 $BA$ 元素方差约为 $r \sigma^4$（独立同分布假设），随 $r$ 线性增长。乘以 $1/r$ 后方差稳定为 $\sigma^4/r$ 量级，避免大 $r$ 时 $\Delta W$ 爆炸。

### 2.5 QLoRA NF4 的信息论最优性

设权重服从 $\mathcal{N}(0, 1)$（标准化后）。量化目标是找 16 个值 $q_1 < \dots < q_{16}$ 与对应的反量化值 $v_1, \dots, v_{16}$，使期望量化误差 $\mathbb{E}[(X - \hat{X})^2]$ 最小。

对于正态分布，**等概率分位量化**（每个区间概率 $1/16$）在固定比特数下接近最优：分位点 $q_i = \Phi^{-1}((i-0.5)/16)$，其中 $\Phi^{-1}$ 为标准正态的分位函数。NF4 即按此构造，使每个 4-bit 码字承载等量概率质量，最大化信息熵。相比均匀 INT4（等距分点），NF4 在权重密集的 0 附近分辨率更高，离群点处分辨率较低——恰好匹配正态权重的分布特征。

### 2.6 PiSSA 初始化的最优性

PiSSA 用 $W_0$ 的前 $r$ 个主成分初始化 $B, A$，使可训练部分一开始就编码了 $W_0$ 的最大能量方向。形式上：

$$
B = U_r \Sigma_r^{1/2}, \quad A = \Sigma_r^{1/2} V_r^\top \implies BA = U_r \Sigma_r V_r^\top = W_r
$$

冻结的"残差" $W_0' = W_0 - W_r = U_{\text{tail}}\Sigma_{\text{tail}}V_{\text{tail}}^\top$ 仅含小奇异值成分。由于 $W_r$ 是 $W_0$ 的最优秩-$r$ 逼近（Eckart-Young），可训练部分承载了"最重要"的变异，梯度更新能更高效地调整这些主方向，收敛更快。

---

## 三、代码实现

完整代码见 `06-高效微调PEFT.py`。下面是关键片段。

### 3.1 LoRA 层实现

```python
import torch
import torch.nn as nn
import math

class LoRALinear(nn.Module):
    """LoRA 包装的线性层：W = W0 + (alpha/r) * B @ A"""

    def __init__(self, in_features: int, out_features: int, r: int = 8,
                 alpha: int = 16, dropout: float = 0.0):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.r = r
        self.alpha = alpha
        self.scaling = alpha / r  # 缩放因子 s

        # 冻结的原始权重（不参与训练）
        self.base = nn.Linear(in_features, out_features, bias=False)
        for p in self.base.parameters():
            p.requires_grad = False

        # LoRA 低秩矩阵
        # A 用高斯初始化，B 用零初始化 -> 初始 BA=0，不破坏原模型
        self.lora_A = nn.Parameter(torch.randn(r, in_features) * 0.01)
        self.lora_B = nn.Parameter(torch.zeros(out_features, r))
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 原始路径（冻结）
        h = self.base(x)
        # LoRA 增量路径：x -> A -> B -> 缩放
        delta = self.lora_B(self.lora_A(self.dropout(x))) * self.scaling
        return h + delta

    def merge(self):
        """训练后将 LoRA 增量合并到 base 权重，推理零开销"""
        with torch.no_grad():
            # delta_W = scaling * B @ A
            self.base.weight.add_(self.scaling * (self.lora_B @ self.lora_A))
            # 合并后置零，避免重复叠加
            self.lora_A.zero_()
            self.lora_B.zero_()
```

**代码讲解**：
- `lora_A` 高斯初始化、`lora_B` 零初始化，保证初始 $\Delta W = BA = 0$。
- `scaling = alpha / r` 使学习率与秩 $r$ 解耦。
- `merge()` 将增量固化进 `base.weight`，合并后等价于普通 Linear，推理无开销。

### 3.2 为现有模型注入 LoRA

```python
def inject_lora(model: nn.Module, r: int = 8, alpha: int = 16,
                target_modules: list = ["q_proj", "v_proj"]):
    """遍历模型，将指定模块替换为 LoRALinear。"""
    for name, module in model.named_children():
        # 递归处理子模块
        if any(t in name for t in target_modules) and isinstance(module, nn.Linear):
            lora_layer = LoRALinear(module.in_features, module.out_features,
                                    r=r, alpha=alpha)
            # 复制原权重到 base
            lora_layer.base.weight.data.copy_(module.weight.data)
            setattr(model, name, lora_layer)
        else:
            inject_lora(module, r, alpha, target_modules)
    return model

# 仅训练 LoRA 参数
model = inject_lora(model, r=8, alpha=16)
lora_params = [p for p in model.parameters() if p.requires_grad]
optimizer = torch.optim.AdamW(lora_params, lr=1e-4)
```

### 3.3 QLoRA 量化与训练（伪代码）

```python
import bitsandbytes as bnb

def quantize_qlora(model, r=8, alpha=16):
    """QLoRA：将 Linear 替换为 4-bit 量化层 + LoRA。"""
    for name, module in model.named_children():
        if isinstance(module, nn.Linear):
            # 用 NF4 量化冻结权重
            quant_linear = bnb.nn.Linear4bit(
                module.in_features, module.out_features,
                bias=module.bias is not None,
                quant_type="nf4",          # NF4 数据类型
                compute_dtype=torch.bfloat16,
                double_quant=True,         # 双量化
            )
            quant_linear.weight = bnb.nn.Params4bit.from_tensor(
                module.weight.data, quant_type="nf4"
            )
            # 在量化层上挂载 LoRA
            setattr(model, name, wrap_lora(quant_linear, r=r, alpha=alpha))
        else:
            quantize_qlora(module, r, alpha)
    return model

# 分页优化器：自动在 GPU/CPU 间分页优化器状态
optimizer = bnb.optim.PagedAdamW32bit(lora_params, lr=1e-4)
```

### 3.4 多 LoRA 切换

```python
def switch_lora(model, lora_state: dict):
    """热切换：用新的 A、B 替换当前 LoRA 参数。"""
    model.load_state_dict(lora_state, strict=False)

# 为不同任务加载不同 LoRA
lora_task_a = torch.load("lora_task_a.pt")  # 仅含 A、B
lora_task_b = torch.load("lora_task_b.pt")

switch_lora(model, lora_task_a)  # 切到任务 A
switch_lora(model, lora_task_b)  # 切到任务 B（无需重载主干）
```

---

## 四、可视化说明

### LoRA 结构与数据流

```
                    LoRA 线性层  W = W0 + (α/r)·B·A

  输入 x ─────┬──────────────────────────┐
              │                            │
              ▼ (冻结)                     ▼ (可训练)
        ┌──────────┐                ┌──────────┐
        │   W0     │                │   A      │  r×k, 高斯初始化
        │  d×k     │                │  r×k     │
        └────┬─────┘                └────┬─────┘
             │                           │  u = A x  (r维)
             │                           ▼
             │                      ┌──────────┐
             │                      │   B      │  d×r, 零初始化
             │                      │  d×r     │
             │                      └────┬─────┘
             │                           │  B u  (d维)
             │                           │ × (α/r)
             │                           ▼
             └──────────► (+) ◄──────────┘
                         │
                         ▼
                       输出 h = W0 x + (α/r) B A x
```

### 方法对比（参数位置）

```
全参微调:        整个 W 都更新            [████████████]  100% 参数

LoRA:            W0 冻结，仅 B、A 更新    [████████████] 冻结
                                          [██] B,A       0.1%~1%

QLoRA:           W0 4bit量化冻结          [████] NF4 冻结 (压缩8x)
                 + LoRA                   [██]  B,A bf16

Adapter:         W0 冻结，插入瓶颈         [████████████] 冻结
                 W_down → σ → W_up        [██]  串联/并行

Prefix-Tuning:   W0 冻结，每层加前缀       [████████████] 冻结
                 P_K, P_V 拼入 KV          [██]  虚拟token
```

### LoRA 合并与切换

```
训练阶段:   W0(冻结) ── + ── (α/r)·B·A(可训练)  → 保存 A、B(几十MB)
                        │
            合并 merge: W_merged = W0 + (α/r)·B·A  → 推理零开销

部署阶段(多任务):
            主干 W0 (共享, 140GB) ─┬─ 任务A: +A_A·B_A  → 推理
                                   ├─ 任务B: +A_B·B_B  → 切换(仅换几十MB)
                                   └─ 任务C: +A_C·B_C  → 切换
```

---

## 五、常见问题与陷阱

1. **LoRA 秩 r 设多大合适**：经验上 $r=8$ 是良好的起点；困难任务或需要学习"新知识"（而非风格迁移）时增大到 32~64；纯风格/格式适配 $r=4$ 甚至 $r=1$ 即可。过大的 $r$ 接近全参微调，可能加剧过拟合与遗忘。

2. **只对 q_proj、v_proj 加 LoRA 效果不够**：默认仅 $W_q, W_v$ 在部分任务上偏弱。实践建议把目标模块扩展到 $W_q, W_k, W_v, W_o$ 全部注意力投影，甚至 FFN 的 gate/up/down，代价是参数量增加但效果更稳。

3. **QLoRA 训练比 LoRA 慢**：因为每次前向需将 NF4 反量化为 bf16，存在额外计算与显存搬运开销（约慢 20%~30%）。但显存大幅节省使得单卡能跑大模型，整体性价比仍高。注意：QLoRA 的梯度只更新 LoRA 参数，不回传到量化权重。

4. **合并 LoRA 后效果变差**：通常是缩放因子未正确应用（漏乘 $\alpha/r$）或合并时 dtype 不一致（bf16 训练但合并到 fp32）。合并前确认 `scaling` 与 dtype 一致。

5. **LoRA 学习率与全参微调不同**：LoRA 参数少、需较大更新，学习率通常比全参微调高 5~10 倍（如全参 1e-5，LoRA 用 1e-4 ~ 3e-4）。过小学习率会导致 LoRA 几乎不学到东西。

6. **Prefix-Tuning 占用上下文**：前缀 token 虽不对应真实文本，但参与 KV Cache，会挤占有效上下文长度。若 $L_p=100$ 且模型上下文 4096，实际可用上下文降至约 3996。长上下文场景慎用。

7. **PiSSA 的 SVD 成本**：对超大权重矩阵做 SVD 需一定时间（一次性，非每步），且需在 CPU 上做以避免 GPU 显存峰值。对超大模型可考虑随机化 SVD 近似。

8. **多 LoRA 服务时的显存**：每个 LoRA 增量虽小，但批量服务多个任务时，每个请求的注意力计算需用对应 LoRA，增加调度复杂度。S-LoRA 等系统通过分页与批处理优化此问题。

---

## 六、实践练习

1. **LoRA 参数量与压缩比计算**（🟢入门）：给定一个 $d=4096$ 的注意力层，$W_q, W_k, W_v, W_o$ 均为 $4096 \times 4096$。计算 $r=8$ 时 LoRA 的可训练参数量与压缩比，对比仅 $q,v$ 与全部 $q,k,v,o$ 的差异。

2. **手写 LoRALinear 并验证梯度**（🟡进阶）：实现 3.1 的 `LoRALinear`，用 `torch.autograd.gradcheck` 验证 $B$、$A$ 梯度与 2.2 节手推公式一致；验证初始（$A=0, B=$ 高斯）时输出等于原 `base` 层。

3. **LoRA vs 全参微调对比实验**（🔴高级）：在一个小型 Transformer（如 6 层、hidden=512）上，分别在 GLUE 风格分类任务上做全参微调与 LoRA（$r=8$），对比验证集准确率、显存占用、训练时间，并报告灾难性遗忘指标（微调前后在保留任务上的表现变化）。

4. **PiSSA 初始化复现与对比**（⚫专家）：对一个预训练小模型某层权重做 SVD，取前 $r$ 主成分构造 PiSSA 初始化；与标准 LoRA（随机初始化）在相同步数下对比损失下降曲线，验证 PiSSA 是否收敛更快。

---

## 七、小结

本节核心要点：

- 全参微调面临存储/显存/遗忘三重困境；PEFT 通过冻结主干、训练少量增量参数破解该困境。
- LoRA 假设权重更新低秩：$\Delta W = BA$，$B$ 零初始化 + $A$ 高斯初始化保证起点不变，缩放 $\alpha/r$ 使学习率与秩解耦，合并后推理零开销。
- QLoRA = NF4 量化 + 双量化 + 分页优化器，使 65B 模型单卡可微调；梯度只更新 LoRA 参数。
- Adapter 引入瓶颈网络（推理有额外开销）；Prefix-Tuning/P-Tuning v2 注入虚拟前缀（占 KV 位置）；PiSSA 用 SVD 主成分初始化加速收敛；DoRA 分解幅度与方向提升效果。
- LoRA 梯度仅依赖 $g, u, x$，无需 $W_0$ 优化器状态，这是显存节省的本质；多 LoRA 切换实现"一模型多能力"高效部署。

---

## 八、扩展阅读

- 📄 **论文**：[LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685) - Hu et al., 2021，LoRA 原始论文
- 📄 **论文**：[QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314) - Dettmers et al., 2023，4-bit 量化微调
- 📄 **论文**：[Parameter-Efficient Transfer Learning for NLP (Adapter)](https://arxiv.org/abs/1902.00751) - Houlsby et al., 2019
- 📄 **论文**：[Prefix-Tuning: Optimizing Continuous Prompts for Generation](https://arxiv.org/abs/2101.00190) - Li & Liang, 2021
- 📄 **论文**：[P-Tuning v2: Prompt Tuning Can Be Comparable to Fine-tuning](https://arxiv.org/abs/2110.07602) - Liu et al., 2022
- 📄 **论文**：[PiSSA: Principal Singular Values and Singular Vectors Adaptation](https://arxiv.org/abs/2404.02948) - Meng et al., 2024
- 📄 **论文**：[DoRA: Weight-Decomposed Low-Rank Adaptation](https://arxiv.org/abs/2402.09353) - Liu et al., 2024
- 📄 **论文**：[Intrinsic Dimensionality Explains the Effectiveness of Language Model Fine-Tuning](https://arxiv.org/abs/2012.13255) - Aghajanyan et al., 2020，低秩假设的理论基础
- 🔗 **资源**：[PEFT 库（HuggingFace）](https://github.com/huggingface/peft) - 支持 LoRA/Adapter/Prefix 等的统一实现
- 🔗 **资源**：[bitsandbytes](https://github.com/bitsandbytes-foundation/bitsandbytes) - QLoRA 的 NF4 量化与分页优化器实现
- ➡️ **下一节**：[模型量化技术](./07-模型量化技术.md)
