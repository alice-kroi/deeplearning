---
title: "推理优化 KV Cache"
module: "llm"
stage: "advanced"
difficulty: "专家"
duration: "3.5小时"
prerequisites: ["Transformer架构", "自注意力机制", "自回归解码", "GPU显存模型", "操作系统虚拟内存概念", "PyTorch基础"]
learning_objectives:
  - "理解自回归解码的瓶颈与 KV Cache 原理，推导 KV 显存公式与注意力计算复杂度"
  - "掌握 PagedAttention 的分页管理机制（block table、碎片消除），类比 OS 虚拟内存"
  - "理解 vLLM 连续批处理（continuous batching）与 iteration-level 调度的吞吐优势"
  - "掌握 Prefix Caching 共享前缀复用 KV 的机制与 Flash-Decoding 的并行策略"
  - "分析 KV Cache 量化对精度的影响，能计算显存与吞吐的工程权衡"
status: "未开始"
created_at: "2026-08-08"
---

# 推理优化 KV Cache

> 难度：专家 | 时长：3.5小时 | 状态：未开始

## 学习目标

完成本课程后，你将能够：

1. 解释自回归解码的重复计算瓶颈，推导 KV Cache 的显存公式与注意力复杂度；
2. 阐述 PagedAttention 的分页管理机制（block table、虚拟内存类比），说明它如何消除碎片；
3. 对比静态批处理与 vLLM 连续批处理（iteration-level 调度）的吞吐差异；
4. 说明 Prefix Caching 复用共享前缀 KV 的机制，以及 Flash-Decoding 的长序列并行策略；
5. 评估 KV Cache 量化（INT8/INT4）的显存节省与精度影响，做出工程选型。

## 前置知识

- Transformer 架构与多头自注意力（详见 `03-advanced/transformer`）
- 自回归解码（next-token prediction）流程
- GPU 显存模型（HBM 带宽、容量）
- 操作系统虚拟内存、分页、页表概念
- PyTorch 基础

---

## 一、概念讲解

LLM 推理分为两个阶段：**预填充（Prefill）** 处理整段 prompt（计算密集），**解码（Decode）** 逐 token 自回归生成（显存带宽密集）。KV Cache 是解码阶段的核心优化，PagedAttention/vLLM/Prefix Caching/Flash-Decoding 则是现代推理引擎围绕它构建的工程体系。

### 1.1 自回归解码与重复计算瓶颈

自回归生成时，每生成一个新 token，注意力需考察"当前 token 对所有历史 token"的关系。若不缓存，第 $t$ 步需重新计算所有前 $t$ 个 token 的 Key/Value，复杂度 $O(t)$；累计 $T$ 步生成总复杂度 $O(T^2 \cdot d)$，且大量计算重复（前 $t-1$ 个 token 的 K/V 与第 $t-1$ 步完全相同）。

**KV Cache 的核心思想**：把每层、每个历史 token 的 Key 和 Value 缓存下来，新 token 只需计算自身的 $q, k, v$，再用新 $k, v$ 追加到缓存，仅做一次"新 query 对全部 key"的注意力。这样每步解码复杂度降为 $O(t \cdot d)$（单次注意力），累计 $O(T^2 \cdot d)$ 仍不变（因每步都要扫全部历史），但**避免了重复的前向计算**，将计算量从 $O(T^2)$ 次完整前向降为 $O(T)$ 次单 token 前向。

### 1.2 KV Cache 显存分析

对单条请求，KV Cache 存储 $L$ 层、序列长度 $s$、hidden 维度 $d$ 的 Key 和 Value：

$$
\text{显存} = 2 \text{ (K,V)} \times L \times s \times d \times \text{dtype\_bytes}
$$

以 Llama-2-70B（$L=80$、$d=8192$、80 头但 GQA 下 KV 头 8、每头 $d_h=128$，实际 KV 维度 $8 \times 128 = 1024$）为例，bf16（2 字节）下：

$$
\text{单条 KV 显存} = 2 \times 80 \times s \times 1024 \times 2 \approx 0.32\,\text{MB} \times s
$$

序列 $s=4096$ 时单条约 1.3 GB；批量 $B=32$ 时约 41 GB——**KV Cache 显存常超过模型权重本身**，成为长序列/高并发推理的首要瓶颈。

> 注意：使用 GQA/MQA（分组/多头查询注意力）可显著减少 KV 头数，从而压缩 KV Cache。Llama-2-70B 的 GQA（8 个 KV 头 vs 64 个 query 头）使 KV 体积降为 1/8。

### 1.3 KV Cache 的显存碎片问题

朴素实现为每条请求预分配"最大序列长度"的连续 KV 显存。这带来两类浪费：

- **内部碎片（internal fragmentation）**：预分配 max_len 但实际生成长度更短，预留空间闲置。实测浪费可达 60%~80%。
- **外部碎片（external fragmentation）**：不同请求的 KV 块大小不一，频繁分配/释放使显存出现空洞，类似 OS 内存碎片。

### 1.4 PagedAttention：分页管理

**PagedAttention**（vLLM, Kwon et al., 2023）借鉴操作系统**虚拟内存分页**思想：将 KV Cache 划分为固定大小的**块（block）**（如每块存 16 个 token 的 KV），逻辑序列通过**块表（block table）** 映射到物理块。

```
逻辑序列 A (token序列)    块表              物理块池 (显存)
[0][1][2][3]...           A → [7][2][5]     0:  闲置
                          B → [1][3][8]      1:  B 的块
                                              2:  A 的块
                                              3:  B 的块
                                              5:  A 的块
                                              7:  A 的块
                                              8:  B 的块
```

**优势**：
- **按需分配**：序列增长时才申请新块，无内部碎片（仅最后一块可能未填满，浪费 ≤ block_size-1 token）。
- **消除外部碎片**：物理块等大，任意空闲块都能用，无空洞。
- **灵活共享**：不同序列的块表可指向同一物理块（用于 Prefix Caching）。

注意力计算时，kernel 按 block table 收集散落的 KV 块参与计算，类似 OS 的页表寻址。

### 1.5 vLLM 连续批处理（Continuous Batching）

传统**静态批处理（static batching）**：一批请求同时进入、同时结束。问题：各请求生成长度差异大，短请求结束后其显存空等长请求，GPU 利用率低。

**连续批处理（continuous batching / iteration-level scheduling）**：在**每个解码步（iteration）** 的边界上动态加入新请求、移除已完成请求：

```
时刻:   t=0    t=1    t=2    t=3    t=4
请求A:  生成   生成   完成↓  ─      ─
请求B:  生成   生成   生成   生成   完成↓
请求C:  ─      ─      加入→  生成   生成
请求D:  ─      ─      ─      ─      加入→
```

vLLM 在每步调度：检查各请求状态，完成的释放 KV 块，新的按显存余量接纳，凑批执行。配合 PagedAttention，显存利用率近 100%，吞吐比静态批处理高 2~4 倍。

### 1.6 Prefix Caching：共享前缀复用

许多请求共享相同前缀（如系统提示、few-shot 示例、文档前缀）。**Prefix Caching** 把这些前缀的 KV Cache 计算一次后缓存，后续命中前缀的请求直接复用，跳过 prefill。

PagedAttention 的块表天然支持：多个序列的块表前若干项指向同一组"前缀物理块"（只读共享）。vLLM 的 Automatic Prefix Caching 自动检测共享前缀并复用，对 RAG、Agent（长系统提示）等场景可大幅降低首 token 延迟（TTFT）与算力。

### 1.7 Flash-Decoding 与 Flash-Attention 推理

**Flash-Attention**（Dao, 2022）通过分块（tiling）计算注意力，避免实例化完整的 $N \times N$ 注意力矩阵，降低 HBM 读写、提升速度。在推理 prefill 阶段直接受益。

**Flash-Decoding**（Dao, 2023）针对**解码阶段**的并行性不足：每步只有 1 个新 query，传统按 batch/头并行，长序列时并行度低。Flash-Decoding 改为**沿 key/value 序列维度分块并行**——把长 KV 切成多块，各块并行算部分 softmax，再跨块归约。这使单条长序列解码也能利用大量 GPU 线程，显著提升长上下文解码吞吐。

### 1.8 KV Cache 量化

为压缩 KV 显存，可对缓存的 K/V 做 INT8/INT4 量化：

- **INT8 KV Cache**：精度损失极小，显存减半。适合高并发长上下文。
- **INT4 KV Cache**：显存降至 1/4，但部分模型/任务有明显精度下降，需配合校准或混合精度（对敏感层保留 FP16）。
- **挑战**：KV 中存在离群值（attention sink 现象，前若干 token 的 KV 幅值异常大），逐张量量化易被拖累。常用逐通道或分组量化，并对前几个 token 保留高精度。

KV Cache 量化对生成质量的影响通常小于权重量化，但会随序列变长累积误差，长上下文场景需谨慎验证。

---

## 二、数学原理

### 2.1 KV Cache 显存公式

设模型 $L$ 层，每层 KV 头数 $h_{\text{kv}}$（GQA 下 $< h_{\text{query}}$），每头维度 $d_h$，序列长度 $s$，批量 $B$，dtype 字节数 $b$（fp16/bf16 为 2）。KV Cache 显存：

$$
M_{\text{KV}} = 2 \cdot L \cdot B \cdot s \cdot h_{\text{kv}} \cdot d_h \cdot b
$$

因子 2 对应 K 与 V。令 $d_{\text{kv}} = h_{\text{kv}} \cdot d_h$（KV 总维度），则：

$$
M_{\text{KV}} = 2 \cdot L \cdot B \cdot s \cdot d_{\text{kv}} \cdot b
$$

**示例**：Llama-2-7B（$L=32$、$h_{\text{kv}}=32$、$d_h=128$，即 $d_{\text{kv}}=4096$），bf16，$B=1$，$s=2048$：

$$
M_{\text{KV}} = 2 \times 32 \times 1 \times 2048 \times 4096 \times 2 = 1\,\text{GB}
$$

对比模型权重（7B × 2B = 14 GB），KV Cache 在长序列下占比可观；70B（GQA, $d_{\text{kv}}=1024$）$B=32, s=4096$ 时 KV 约 41 GB，超过权重。

### 2.2 注意力计算复杂度

对单次注意力，query 数 $N_q$、key/value 数 $N_{\text{kv}}$、头维 $d_h$：

$$
\text{FLOPs} = 2 N_q N_{\text{kv}} d_h \quad (\text{QK}^\top) \;+\; 2 N_q N_{\text{kv}} d_h \quad (\text{AV}) = 4 N_q N_{\text{kv}} d_h
$$

- **Prefill**：$N_q = N_{\text{kv}} = s$（prompt 长度），复杂度 $O(s^2 d_h)$，计算密集。
- **Decode（有 KV Cache）**：$N_q = 1$，$N_{\text{kv}} = t$（当前步历史长度），复杂度 $O(t \cdot d_h)$。每步只需算 1 个 query 对 $t$ 个 key 的注意力，计算量小但需读取全部 KV——**显存带宽密集**，是解码阶段的瓶颈所在。

累计 $T$ 步解码的总注意力 FLOPs 为 $\sum_{t=1}^{T} O(t \cdot d_h) = O(T^2 d_h)$，但因每步只算单 query，实际墙钟时间主要花在 KV 的 HBM 读取上。

### 2.3 KV Cache 的带宽瓶颈分析

解码每步需从 HBM 读取全部 KV Cache 参与注意力。读取数据量：

$$
\text{读/步} = 2 \cdot L \cdot B \cdot s \cdot d_{\text{kv}} \cdot b = M_{\text{KV}} \text{（单步等于全部缓存）}
$$

每步算术强度（FLOPs / 字节）约为 $d_h$（每个 KV 元素参与约 $O(d_h)$ 次乘加）。对 $d_h=128$，算术强度约 128，而 GPU 的 roofline 平衡点常在 50~100，因此**解码阶段偏带宽受限**。这就是为何 Flash-Decoding、KV 量化、GQA（减少 $d_{\text{kv}}$）对解码吞吐至关重要——它们降低 HBM 读取量。

### 2.4 PagedAttention 的碎片分析

设块大小 $B_s$（token/块），序列实际长度 $s$。

- **朴素预分配**：分配 max_len 连续空间，若 $s < \text{max\_len}$，浪费 $\text{max\_len} - s$ token。批量下浪费率 $= 1 - \mathbb{E}[s]/\text{max\_len}$，实测 60%~80%。
- **PagedAttention**：分配 $\lceil s / B_s \rceil$ 块，最后一块浪费 $B_s - (s \bmod B_s)$ token，平均浪费 $\le (B_s - 1)/2$。浪费率 $\approx B_s / (2s)$，当 $s \gg B_s$ 时趋近 0。

以 $B_s = 16$、$s = 512$ 为例，PagedAttention 浪费率约 $16/(2 \times 512) \approx 1.6\%$，对比朴素预分配的 60%+，显存利用率大幅提升。$B_s$ 越小越省显存但块表越长、kernel 调度开销上升，工程上 $B_s \in [8, 32]$ 是折中。

### 2.5 Prefix Caching 的命中收益

设共享前缀长度 $p$、每请求独有后缀平均长度 $g$。无缓存时每请求 prefill 成本 $O((p+g)^2)$；有缓存且命中时，前缀 KV 复用，只需 prefill 后缀 $O(g \cdot (p+g))$（后缀 query 对全部 key 含前缀的注意力）。当 $p \gg g$（如长系统提示 + 短问题），prefill 算力节省约 $p/(p+g)$ 倍，首 token 延迟显著下降。

---

## 三、代码实现

完整代码见 `08-推理优化KVCache.py`。下面是关键片段。

### 3.1 朴素 KV Cache 注意力

```python
import torch
import torch.nn as nn

class CachedAttention(nn.Module):
    """带 KV Cache 的单头注意力（教学版）。"""

    def __init__(self, d_model: int):
        super().__init__()
        self.q = nn.Linear(d_model, d_model)
        self.k = nn.Linear(d_model, d_model)
        self.v = nn.Linear(d_model, d_model)
        self.d_model = d_model
        # KV Cache：初始为 None
        self.cache_k = None
        self.cache_v = None

    def forward(self, x: torch.Tensor, use_cache: bool = True):
        # x: (B, T, d)  解码时 T 通常为 1
        q = self.q(x)
        k = self.k(x)
        v = self.v(x)
        if use_cache and self.cache_k is not None:
            # 追加新 k, v 到缓存
            k = torch.cat([self.cache_k, k], dim=1)
            v = torch.cat([self.cache_v, v], dim=1)
        self.cache_k = k          # 更新缓存
        self.cache_v = v
        # 缩放点积注意力
        scores = q @ k.transpose(-2, -1) / (self.d_model ** 0.5)
        # 因果掩码（解码时新 token 可看全部历史）
        attn = scores.softmax(dim=-1)
        return attn @ v

    def reset_cache(self):
        self.cache_k = None
        self.cache_v = None
```

**代码讲解**：解码时 `x` 仅含 1 个新 token，`q` 也只有 1 行，但 `k, v` 追加缓存后包含全部历史。注意力计算为新 query 对全部 key。

### 3.2 KV Cache 显存估算

```python
def kv_cache_memory(L, B, s, h_kv, d_h, bytes_per_elem=2):
    """估算 KV Cache 显存（GB）。"""
    d_kv = h_kv * d_h
    mem = 2 * L * B * s * d_kv * bytes_per_elem
    return mem / (1024 ** 3)

# Llama-2-7B (GQA 无, 32 KV头)
print(kv_cache_memory(L=32, B=1, s=2048, h_kv=32, d_h=128))  # ~1.0 GB
# Llama-2-70B (GQA, 8 KV头)
print(kv_cache_memory(L=80, B=32, s=4096, h_kv=8, d_h=128))  # ~10 GB? 实际约 10.5
```

### 3.3 PagedAttention 块表（简化）

```python
class PagedKVCache:
    """简化版分页 KV Cache：块表映射逻辑序列到物理块。"""

    def __init__(self, num_blocks: int, block_size: int, d_kv: int, L: int):
        self.block_size = block_size
        self.num_blocks = num_blocks
        # 物理块池：(num_blocks, block_size, d_kv) 每层
        self.blocks = torch.zeros(num_blocks, block_size, d_kv)
        self.free_blocks = list(range(num_blocks))   # 空闲块索引
        self.block_tables = {}                       # seq_id -> [物理块索引]

    def allocate(self, seq_id: str, num_tokens: int):
        """为序列按需分配块。"""
        import math
        num_needed = math.ceil(num_tokens / self.block_size)
        allocated = [self.free_blocks.pop() for _ in range(num_needed)]
        self.block_tables[seq_id] = allocated

    def append_token(self, seq_id: str, kv: torch.Tensor, logical_pos: int):
        """把某 token 的 KV 写入对应物理块。"""
        block_idx = logical_pos // self.block_size
        offset = logical_pos % self.block_size
        phys = self.block_tables[seq_id][block_idx]
        self.blocks[phys, offset] = kv

    def free(self, seq_id: str):
        """序列结束，归还块。"""
        for b in self.block_tables[seq_id]:
            self.free_blocks.append(b)
        del self.block_tables[seq_id]
```

### 3.4 连续批处理调度（伪代码）

```python
def continuous_batching_step(running, waiting, engine):
    """单步调度：移除已完成、按显存接纳新请求。"""
    # 1. 移除已生成结束符的请求，释放其 KV 块
    finished = [r for r in running if r.done]
    for r in finished:
        engine.free_kv(r.id)
        running.remove(r)
    # 2. 按显存余量从等待队列接纳新请求
    while waiting and engine.free_kv_blocks() > 0:
        new_req = waiting.pop(0)
        if engine.can_allocate(new_req):
            engine.allocate_kv(new_req.id, new_req.prompt_len)
            running.append(new_req)
        else:
            waiting.insert(0, new_req)
            break
    # 3. 对所有 running 请求执行一步解码（凑批）
    engine.step(running)
```

---

## 四、可视化说明

### KV Cache 工作原理

```
第1步解码 (生成 token₅):
  历史: t₁ t₂ t₃ t₄  (KV已缓存)
  新token: t₅

  无缓存: 重算 t₁..t₅ 的 K,V → 重复计算
  有缓存:
    KV Cache: [K₁V₁][K₂V₂][K₃V₃][K₄V₄]   (第l层)
                        ↓ 追加
              [K₁V₁][K₂V₂][K₃V₃][K₄V₄][K₅V₅]
    新 query q₅ 只与全部 K 做注意力 → O(t) 而非 O(t²) 重算
```

### PagedAttention 分页

```
朴素连续分配 (碎片严重):
  请求A: [████████████░░░░░░░░] 预留max_len, 实际短 → 内部碎片
  请求B: [██░░]                短请求后释放, 留空洞 → 外部碎片
  显存: AAAAABBBB_______AAAAA_______  (大量闲置)

PagedAttention 分页 (块大小=4):
  块表:  A → [块7][块2][块5]      物理: 等大块, 无空洞
         B → [块1][块3]           按需分配, 最后块最多浪费3 token
  显存: [7][2][5][1][3][ ][ ][ ]  → 利用率近100%
```

### 连续批处理 vs 静态批处理

```
静态批处理 (凑齐同进同出):
  t:   0    1    2    3    4    5    6
  A:   █    █    █    ✓    .    .    .    ← A 完成后空等
  B:   █    █    █    █    █    █    ✓    ← GPU 资源被 A 占着浪费
  利用率低

连续批处理 (每步动态调度):
  t:   0    1    2    3    4    5    6
  A:   █    █    █    ✓
  B:   █    █    █    █    █    █    ✓
  C:                    █    █    █    █   ← A 完成立刻填入 C
  D:                         █    █    █   ← 持续满载
  利用率高 (吞吐 2~4x)
```

### Prefix Caching 共享

```
系统提示 (共享前缀 p=2000 tokens):
  请求A: [系统提示(2000)] + "问题A"        块表A: [共享块0..N][A独有]
  请求B: [系统提示(2000)] + "问题B"        块表B: [共享块0..N][B独有]
                    ↓
  共享前缀 KV 只算一次, 多请求只读复用 → TTFT 大降
```

---

## 五、常见问题与陷阱

1. **KV Cache 显存被低估**：很多人只算模型权重，忽略 KV Cache。长序列/高并发下 KV 常超过权重（70B、$B=32$、$s=4096$ 时 KV 约 41GB）。容量规划必须含 KV。GQA/MQA 能有效压缩 KV。

2. **块大小选择**：PagedAttention 的 $B_s$ 太小则块表长、kernel 调度开销大；太大则最后一块浪费多、并发粒度粗。vLLM 默认 $B_s=16$，一般 8~32 之间。

3. **连续批处理的尾延迟**：高并发下若调度偏向吞吐，长请求可能被反复插队。需配合公平调度策略（如 vLLM 的先来先服务 + 显存余量判断）。

4. **Prefix Caching 的命中率依赖**：若请求前缀差异大（无共享），缓存不命中反而增加查表开销。需根据负载特征启用——RAG/Agent 场景收益高，多样短问答场景收益低。

5. **KV 量化导致长序列退化**：INT8 KV 通常安全，但 INT4 KV 在长序列下误差累积，可能出现重复、遗忘。务必在目标长度下验证 PPL/质量；对 attention sink（前几个 token 的大幅值 KV）保留高精度。

6. **解码阶段是带宽瓶颈而非算力瓶颈**：盲目升级算力（更高 TFLOPS）对解码吞吐提升有限，应优先降低 KV 读取量（GQA、KV 量化、Flash-Decoding）或提升 HBM 带宽。

7. **混淆 prefill 与 decode 的优化重点**：prefill 是计算密集（可用 Flash-Attention、tensor 并行）；decode 是带宽密集（靠 KV Cache、PagedAttention、连续批处理）。两者优化手段不同，推理引擎需分别处理。

8. **GQA/MQA 与质量**：MQA（所有 query 共享 1 组 KV）压缩最激进但可能掉点；GQA（分组共享）是质量与显存的平衡，Llama-2/3 普遍采用。选择时需评估下游任务影响。

---

## 六、实践练习

1. **KV Cache 显存计算**（🟢入门）：用 3.2 的公式计算 Llama-2-7B 在 $B=8$、$s=4096$、bf16 下的 KV Cache 显存，并与模型权重（14GB）对比，分析 KV 占比随序列长度的变化。

2. **实现带 KV Cache 的注意力**（🟡进阶）：实现 3.1 的 `CachedAttention`，对比"有缓存"与"无缓存"生成 100 个 token 的墙钟时间，验证缓存避免重复计算带来的加速。

3. **PagedAttention 碎片模拟**（🔴高级）：实现 3.3 的 `PagedKVCache`，模拟 32 条长度不一的请求（max_len=2048，实际长度 100~2000 随机），对比朴素预分配与分页的显存利用率，计算浪费率。

4. **KV Cache INT8 量化影响分析**（⚫专家）：对一个小型 Transformer 的 KV Cache 做 INT8 量化（逐通道），在长序列（如 1024）生成任务上对比量化前后输出 token 的一致性与 PPL 变化，分析误差累积效应。

---

## 七、小结

本节核心要点：

- 自回归解码重复计算历史 K/V 是瓶颈；KV Cache 缓存每层历史 K/V，使每步解码只算 1 个新 query，将计算从 $O(T^2)$ 次完整前向降为 $O(T)$ 次单 token 前向。
- KV 显存 $M_{\text{KV}} = 2 \cdot L \cdot B \cdot s \cdot d_{\text{kv}} \cdot b$；长序列/高并发下常超权重，是首要瓶颈。GQA/MQA 压缩 $d_{\text{kv}}$。
- PagedAttention 借鉴 OS 分页：固定大小块 + 块表映射，按需分配、消除内外碎片，显存利用率近 100%，并支持块级共享。
- vLLM 连续批处理在每步边界动态进出请求，吞吐比静态批处理高 2~4×；Prefix Caching 复用共享前缀 KV 降低 TTFT。
- 解码阶段是带宽瓶颈（每步读全部 KV），算术强度约 $d_h$；Flash-Decoding 沿 KV 维度并行提升长序列解码吞吐；KV 量化（INT8 近无损、INT4 需验证）压缩读取量。

---

## 八、扩展阅读

- 📄 **论文**：[Efficient Memory Management for Large Language Model Serving with PagedAttention (vLLM)](https://arxiv.org/abs/2309.06180) - Kwon et al., 2023
- 📄 **论文**：[FlashAttention: Fast and Memory-Efficient Exact Attention](https://arxiv.org/abs/2205.14135) - Dao, 2022
- 📄 **论文**：[Flash-Decoding for long-context inference](https://crfm.stanford.edu/2023/10/12/flashdecoding.html) - Dao, 2023
- 📄 **论文**：[Fast Transformer Decoding: One Write-Head is All You Need (MQA)](https://arxiv.org/abs/1911.02150) - Shazeer, 2019
- 📄 **论文**：[GQA: Training Generalized Multi-Query Transformer Models](https://arxiv.org/abs/2305.13245) - Ainslie et al., 2023
- 📄 **论文**：[Orca: A Distributed Serving System for Transformer-Based Generative Models (continuous batching)](https://www.usenix.org/conference/osdi22/presentation/yu) - Yu et al., OSDI 2022
- 📄 **论文**：[Efficient Generative LLM Inference Using Phase Prediction (attention sink)](https://arxiv.org/abs/2309.17453) - StreamingLLM 相关
- 🔗 **资源**：[vLLM 文档](https://docs.vllm.ai/) - PagedAttention 与连续批处理实现
- 🔗 **资源**：[FlashAttention 实现](https://github.com/Dao-AILab/flash-attention)
- ➡️ **下一节**：[投机解码与推测](./09-投机解码与推测.md)
