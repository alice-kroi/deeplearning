---
title: "RAG进阶"
module: "llm"
stage: "advanced"
difficulty: "专家"
duration: "4小时"
prerequisites: ["RAG与Agent基础", "大语言模型", "向量检索基础", "Transformer架构", "对比学习"]
learning_objectives:
  - "深入理解 RAG 完整流水线：索引、检索、生成三阶段的工程细节与权衡"
  - "掌握多种索引结构（HNSW/IVF/层级索引/摘要索引）与分块策略"
  - "理解稠密 / 稀疏 / 混合检索、Cross-Encoder 重排的数学原理与工程实现"
  - "熟悉高级 RAG 范式：HyDE / Self-RAG / GraphRAG / RAG-Fusion / 自适应检索"
  - "掌握 RAG 评估指标（Faithfulness / Context Precision / Recall）与 Ragas 框架"
status: "未开始"
created_at: "2026-08-08"
---

# RAG进阶

> 难度：专家 | 时长：4小时 | 状态：未开始

## 学习目标

完成本课程后，你将能够：
1. 设计端到端的 RAG 系统，权衡 chunk size、检索 Top-k、重排深度等关键超参
2. 实现稠密 + BM25 混合检索与 Cross-Encoder 重排，并能解释每个环节的数学原理
3. 在生产场景中部署 Self-RAG / GraphRAG / HyDE 等高级范式
4. 用 Ragas 等框架量化 RAG 系统的 Faithfulness、Context Recall、Answer Relevancy
5. 诊断 RAG 系统常见失败模式（检索失败、上下文噪声、答案不忠实）并对应改进

## 前置知识

- RAG 基础流程（embedding + 余弦相似度 + Top-k）
- Transformer 与注意力机制
- 对比学习与 InfoNCE 损失
- 句向量模型（SimCSE / BGE / E5）
- 基础图论与 nearest neighbor 搜索

---

## 一、概念讲解

**检索增强生成（Retrieval-Augmented Generation, RAG）** 通过在生成前从外部知识库检索相关文档，把 LLM 的参数化知识（parametric memory）与非参数化记忆（non-parametric memory）解耦：事实由知识库承载，模型只负责"语言能力 + 推理 + 引用"。这一节我们深入到 RAG 的每个环节，远超"embedding + 余弦"的入门叙述。

### 1.1 RAG 流水线总览

完整 RAG 系统可拆为三大阶段，每个阶段都有数十种工程选择：

```
┌─────────────────────────────────────────────────────────────────┐
│ 离线索引阶段 (Indexing)                                          │
│   原始文档 → 清洗 → 分块(Chunking) → 元数据标注                  │
│          → Embedding 编码 → 写入向量数据库 (+原文 +元数据)        │
│   可选：层级索引、摘要索引、知识图谱索引                          │
├─────────────────────────────────────────────────────────────────┤
│ 在线检索阶段 (Retrieval)                                        │
│   用户 Query → 查询改写/扩展 → Embedding                         │
│          → 向量检索 (Top-k1) → 混合检索(BM25+稠密)              │
│          → 重排序 (Cross-Encoder, Top-k2) → 上下文组装           │
├─────────────────────────────────────────────────────────────────┤
│ 生成阶段 (Generation)                                           │
│   Prompt 模板（系统+上下文+问题）→ LLM 推理                      │
│          → 引用标注 → 后处理(去重/校验) → 输出                   │
│   可选：Self-RAG 自反思、FLARE 前向激活检索                      │
└─────────────────────────────────────────────────────────────────┘
```

**朴素 RAG vs 进阶 RAG vs 模块化 RAG** 的三阶段分类（Gao et al., 2024 综述）：

| 类型 | 特征 | 代表 |
|------|------|------|
| 朴素 RAG (Naive) | 一次检索 + 直接拼接 | Lewis et al. 2020 原始 RAG |
| 进阶 RAG (Advanced) | 在检索前后加优化（改写、重排、压缩） | HyDE、Rewrite-Retrieve-Read |
| 模块化 RAG (Modular) | 检索-生成解耦为可插拔模块，支持多轮迭代 | Self-RAG、FLARE、RA-DIT |

### 1.2 索引：分块策略 (Chunking)

分块决定检索粒度，是 RAG 系统最敏感的超参之一。

**1. 固定长度分块 (Fixed-size chunking)**
- 按 token 数（如 256/512/1024）切分，加 `overlap`（如 50 token）防止语义断裂
- 优点：简单；缺点：可能切断句子、表格、代码块

**2. 结构感知分块 (Structure-aware)**
- 按句子 / 段落 / Markdown 标题 / HTML 标签切分
- 递归分块（LangChain `RecursiveCharacterTextSplitter`）：按 `["\n\n", "\n", ". ", " "]` 优先级递归切分

**3. 语义分块 (Semantic Chunking)**
- 用 embedding 计算相邻句子相似度，在相似度骤降处切分（Kamradt 2023）
- 优点：边界贴合语义；缺点：计算开销

**4. 文档层级切分 (DocumentHierarchy)**
- 大文档 → 章节标题 → 段落 → 句子，建立父子结构
- 检索时用叶子（细粒度），生成时回溯父节点（粗粒度），即 **Parent Document Retrieval**

**5. 摘要索引 (Summary Index)**
- 对每个文档生成 LLM 摘要，摘要用于检索，命中后取原文
- 适合长文档（财报、论文）

**6. 倒排多向量索引 (Multi-Vector Indexing)**
- 单文档生成多个子向量（章节摘要、假设问题、关键词）
- 检索时融合，提升召回

**chunk size 的工程经验权衡**：

| chunk size | 检索精度 | 上下文完整性 | LLM 输入成本 | 适合场景 |
|-----------|---------|------------|-------------|---------|
| 128-256 | 高（精确） | 差（信息碎片） | 低 | QA、定义查询 |
| 512-1024 | 中 | 好 | 中 | 通用文档 |
| 2048+ | 低（粗） | 优秀 | 高 | 长文档总结 |

经验法则：**chunk size ≈ embedding 模型最优输入长度**（如 BGE-large 训练于 512 token）。重叠设为 chunk size 的 10%~25%。

### 1.3 Embedding 模型

**1. 稠密 Embedding（Dense Embedding）**
- 基于双向 Transformer（BERT 系）：mean pooling / [CLS] 得到定长向量
- 主流：BGE-large、E5-large、text-embedding-3、GTE、Jina-embeddings
- 维度：768 / 1024 / 1536 / 3072

**2. 指令微调 Embedding（Instruction-tuned Embedding）**
- E5 / BGE / GTE 在对比训练时加入任务前缀指令：`"query: ..."` / `"passage: ..."`
- 让同一模型适应多种任务（QA、相似句、分类检索）
- 训练数据：MS-MARCO、NQ、HotpotQA 等千万级 query-passage 对

**3. 多向量检索 (Multi-Vector / ColBERT 风格)**
- 不把文档压缩为单向量，而是保留 token 级向量序列
- 检索时用 **MaxSim**：query 每个 token 与文档所有 token 算相似度取 max，再求和
- 精度更高但存储成本大（N × 768 维 vs 768 维）

**4. Matryoshka Embedding（套娃向量）**
- 训练时让向量的前 64/128/256/.../768 维都可用作独立 embedding
- 推理时可按需截断：粗筛用低维（快），精排用高维（准）
- text-embedding-3-large 原生支持

### 1.4 向量数据库

主流向量数据库对比：

| 数据库 | 索引算法 | 部署 | 特色 |
|--------|---------|------|------|
| **FAISS** | IVF / HNSW / PQ / IVFPQ | 库（非服务） | Meta 出品，单机极快，无 CRUD |
| **Milvus** | IVF / HNSW / DiskANN | 分布式 | 云原生、十亿级、标量过滤 |
| **Chroma** | HNSW | 嵌入式 / 服务 | 轻量、开发友好 |
| **Qdrant** | HNSW | 服务 | Rust 实现、Payload 过滤强 |
| **Weaviate** | HNSW | 服务 | 内置混合检索、模块化 |
| **pgvector** | IVFFlat / HNSW | Postgres 扩展 | 与业务库共置、ACID |
| **Pinecone** | 专有 | SaaS | 全托管 |

**核心索引算法**：

- **IVF (Inverted File Index)**：用 k-means 把向量空间分成 `nlist` 个簇，查询时只扫描最近 `nprobe` 个簇。复杂度 $O(N \cdot nprobe / nlist)$。精度换速度，适合千万级以上。

- **HNSW (Hierarchical Navigable Small World)**：多层跳表式图，每层节点数指数递减。查询从顶层粗粒度导航到底层精细匹配。查询复杂度 $O(\log N)$，召回率高，但内存占用大（需存图结构）。

- **PQ (Product Quantization)**：把 D 维向量切成 M 段，每段独立 k-means 量化。压缩比 8-64x，精度损失可控。常与 IVF 组合（IVFPQ）。

- **DiskANN**：把图索引放在 SSD，RAM 只放压缩向量，支持十亿级向量低成本部署。

### 1.5 相似度度量

给定查询向量 $q$ 与文档向量 $d$：

**点积 (Dot Product)**：$\text{sim}(q, d) = q^\top d$。当 embedding 已 L2 归一化时等价于余弦。

**余弦相似度 (Cosine)**：$\text{sim}(q, d) = \frac{q^\top d}{\|q\| \|d\|}$。归一化后范围 $[-1, 1]$，对向量模长不敏感，最常用。

**L2 距离 (Euclidean)**：$\text{dist}(q, d) = \|q - d\|_2$。当 embedding 已归一化时，$L_2^2 = 2 - 2 \cos$，与余弦单调等价。

**实际选择**：训练时归一化的 embedding（BGE/E5）→ 余弦或点积皆可；未归一化的 → 必须用余弦或先归一化。FAISS 索引 `IndexFlatIP` / `IndexFlatL2` 决定度量。

### 1.6 检索方法

**1. 稠密检索 (Dense Retrieval)**
- 优势：捕捉语义相似（同义、跨语言）
- 劣势：对精确关键词（产品型号、人名）弱；黑盒难调试

**2. 稀疏检索 (Sparse Retrieval)**
- BM25（Robertson 1994，Lucene/Elasticsearch 默认）：基于 TF-IDF 的概率检索，对关键词命中敏感
- SPLADE：用 BERT 学习稀疏权重向量，兼具语义与稀疏性

**3. 混合检索 (Hybrid Retrieval)**
- 同时跑 BM25 与稠密检索，融合结果
- 融合方法：
  - **加权求和**：$s = \alpha \cdot \text{norm}(s_{dense}) + (1-\alpha) \cdot \text{norm}(s_{bm25})$
  - **RRF (Reciprocal Rank Fusion)**：$s(d) = \sum_{r \in \text{rankers}} \frac{1}{k + \text{rank}_r(d)}$，常用 $k=60$，无需归一化
- 实测：混合检索在多数真实数据集上比单方法提升 5%~15%

### 1.7 重排序 (Reranking)

为什么需要重排？双塔检索（query/doc 独立编码）速度快但精度受限——query 与 doc 之间无交互。Cross-Encoder 把 `[query, doc]` 拼接送入 Transformer，所有 token 互相注意，精度高但慢（$O(N_{topk1})$ 次完整前向）。

**两阶段检索架构**：

```
全库 N=10^7 文档
    │ 稠密/BM25 双塔检索（快）
    ▼
Top-k1 = 100 候选（高召回、低精度）
    │ Cross-Encoder 重排（慢但准）
    ▼
Top-k2 = 5 最终上下文（高精度）
```

**Cross-Encoder 模型**：
- bge-reranker-large、Cohere Rerank、Jina-reranker
- 训练：query-doc 对 + 标签（相关/不相关 或 0-1 评分），用 BCE / MSE / RankNet 损失

**LLM Rerank**：
- 让 LLM 直接对候选文档打分（"以下文档与问题的相关性 0-10 分"）
- 适合无专用 reranker 时；成本高，精度不一定优于 Cross-Encoder
- 代表：RankGPT（用 LLM 做 listwise 重排，类似 LLM 当排序算法）

### 1.8 高级 RAG 范式

**1. 查询改写 / 扩展 (Query Rewriting)**
- 多查询生成：LLM 把原查询改写为 N 个变体，分别检索后融合（Multi-Query Retriever）
- 子问题分解：复杂问题拆为多个子问题各自检索

**2. HyDE (Hypothetical Document Embeddings, Gao et al. 2022)**
- 让 LLM 先生成一个"假设答案"（哪怕不准确），用其 embedding 检索
- 直觉：假设答案与真实文档同分布（answer-like），比 query（question-like）更接近文档
- 流程：`q → LLM生成假答案 h → embed(h) → 检索 → 用真实文档生成`

**3. RAG-Fusion**
- HyDE 升级版：多查询生成 + RRF 融合
- 多角度查询提升召回多样性

**4. Step-back Prompting**
- LLM 先生成更抽象的"回退问题"（"X 的历史背景？"）检索原理，再回答原问题
- 适合需要先验知识的推理

**5. Self-RAG (Asai et al. 2023)**
- 训练 LLM 输出"反思 token"：`[Retrieve]` / `[Relevant]` / `[No Support]` / `[Partially Support]` / `[Useful]`
- 模型自主决定何时检索、检索结果是否相关、答案是否被支持
- 训练数据：用规则启发式 + GPT-4 标注反思 token
- 优势：避免无谓检索（事实型问题）；强制引用（防幻觉）

**6. FLARE (Forward-Looking Active Retrieval, Jiang et al. 2023)**
- 边生成边检索：检测下一 token 的对数概率低于阈值时，用已生成内容作为 query 触发检索
- 主动检索，避免一次性检索漏掉的关键信息

**7. GraphRAG (Microsoft 2024)**
- 把文档抽取为实体-关系图（LLM 抽取），社区检测（Leiden 算法）分簇，每簇生成摘要
- 全局问题（"本书主题？"）通过汇总社区摘要回答，克服传统 RAG 局部性
- 适合长篇叙事 / 跨文档推理

**8. 自适应检索 (Adaptive RAG, Jeong et al. 2024)**
- 训练分类器判断查询复杂度：简单（直接答）/ 中等（单次检索）/ 复杂（多步检索）
- 避免简单查询浪费检索，复杂查询检索不足

### 1.9 RAG 训练范式

**检索器与生成器可独立训练也可联合训练**：

| 范式 | 检索器 | 生成器 | 代表 |
|------|--------|--------|------|
| 检索器-free | 不用 | 直接 | GPT-4（依赖参数知识） |
| 检索器-frozen | 现成（BGE） | 现成 LLM | 通用 RAG |
| 检索器-trained | 微调（领域 QA 数据） | 现成 LLM | 领域适配 |
| RA-DIT | 微调 | 微调（交替） | Lin et al. 2023 |
| Self-RAG | 微调 | 微调（含反思 token） | Asai et al. 2023 |

**RA-DIT** 关键思想：固定生成器训检索器（让检索器给出生成器偏好的文档），再固定检索器训生成器（让生成器善用检索结果），交替进行。

---

## 二、数学原理

### 2.1 向量相似度与点积形式

设 query 向量 $q \in \mathbb{R}^d$，文档库 $D = \{d_1, \dots, d_N\}$，$d_i \in \mathbb{R}^d$。

余弦相似度：

$$
\text{cos}(q, d_i) = \frac{q \cdot d_i}{\|q\|_2 \|d_i\|_2}
$$

若 $q, d_i$ 均 L2 归一化（$\|q\|=\|d_i\|=1$），则 $\text{cos}(q, d_i) = q \cdot d_i$，余弦与点积等价。此时 L2 距离：

$$
\|q - d_i\|_2^2 = \|q\|^2 + \|d_i\|^2 - 2 q \cdot d_i = 2 - 2 \cos(q, d_i)
$$

即在归一化条件下，最大化余弦 ⟺ 最小化 L2 距离，三度量等价。

### 2.2 BM25 评分

BM25 是基于概率检索模型 (BIM) 的改进。给定 query $q$ 由词项 $t_1, \dots, t_m$ 组成，文档 $d$ 的 BM25 得分：

$$
\text{BM25}(q, d) = \sum_{t \in q} \text{IDF}(t) \cdot \frac{f(t, d) \cdot (k_1 + 1)}{f(t, d) + k_1 \cdot \left(1 - b + b \cdot \frac{|d|}{\text{avgdl}}\right)}
$$

其中：
- $f(t, d)$：词项 $t$ 在文档 $d$ 中的频次
- $|d|$：文档 $d$ 长度；$\text{avgdl}$：库内平均文档长度
- $k_1 \in [1.2, 2.0]$：词频饱和参数（典型 $1.5$）
- $b \in [0, 1]$：文档长度归一化强度（典型 $0.75$）
- $\text{IDF}(t) = \log\frac{N - n(t) + 0.5}{n(t) + 0.5}$，$n(t)$ 为含 $t$ 的文档数

**直觉**：
- $f(t,d)$ 项随词频增长但饱和（避免重复堆词刷分）
- 文档长度归一化项惩罚长文档（长文档更易"碰巧"包含词）
- IDF 给罕见词更高权重

### 2.3 Embedding 对比学习损失（InfoNCE）

稠密检索器训练用对比损失：

$$
\mathcal{L} = -\log \frac{\exp(\text{sim}(q, d^+)/\tau)}{\exp(\text{sim}(q, d^+)/\tau) + \sum_{d^- \in \mathcal{N}} \exp(\text{sim}(q, d^-)/\tau)}
$$

- $\tau$：温度系数（典型 $0.01$ ~ $0.05$），越小对比越"硬"
- $\mathcal{N}$：负样本集合，可为 in-batch negatives 或 hard negatives
- 当 $\tau \to 0$ 时退化为 hard triplet

**困难负样本挖掘 (Hard Negative Mining)**：BM25 检索与 query 词面相似但语义无关的文档作为困难负样本，显著提升检索器精度。

### 2.4 Cross-Encoder 评分

设 cross-encoder 输入 $[\text{CLS}] q [\text{SEP}] d [\text{SEP}]$，输出标量 $s_\phi(q, d) \in \mathbb{R}$。训练用成对损失（margin ranking）：

$$
\mathcal{L}_{\text{rerank}} = -\log \sigma\left(s_\phi(q, d^+) - s_\phi(q, d^-)\right)
$$

即 Bradley-Terry 形式：让正样本得分高于负样本。

### 2.5 ColBERT 的 MaxSim

ColBERT 把 query 和 doc 各自编码为 token 级向量序列 $q_1, \dots, q_L$ 与 $d_1, \dots, d_M$。匹配分数：

$$
s(q, d) = \sum_{i=1}^{L} \max_{j=1}^{M} \cos(q_i, d_j)
$$

直觉：query 的每个 token 找到 doc 中最匹配的 token（"晚绑定"），比单向量更精细。

### 2.6 HNSW 查询复杂度

HNSW 构建多层图，第 $l$ 层节点数 $N_l \approx N \cdot e^{-l}$（指数衰减）。查询从顶层出发，每层用贪心搜索找到局部最优，下降一层。

查询复杂度近似 $O(\log N)$（vs IVF 的 $O(N \cdot nprobe / nlist)$）。空间复杂度 $O(N \log N)$（图边数）。

### 2.7 RAG-Fusion 的 RRF 融合

RRF (Cormack et al. 2009) 不依赖分数绝对值，只用排名：

$$
\text{RRF}(d) = \sum_{r=1}^{R} \frac{1}{k + \text{rank}_r(d)}
$$

- $R$：检索器数量
- $\text{rank}_r(d)$：文档 $d$ 在第 $r$ 个检索器结果中的排名（1-based）
- $k$：平滑常数（推荐 60）

RRF 优势：不需要分数校准（不同检索器分数量纲不同），鲁棒。

### 2.8 Self-RAG 的反射 token 概率

Self-RAG 在生成时按需插入反思 token，过程可写成：

$$
P(y | q) = \prod_t P(y_t | q, h_{<t}, y_{<t}) \cdot P(r_t | q, h_{<t}, y_{<t})
$$

其中 $r_t \in \{[\text{Retrieve}], [\text{Relevant}], [\text{NoSupport}], \dots\}$。当 $P([\text{Retrieve}] | \cdots) > \tau_{\text{ret}}$ 时触发检索，检索后用 $P([\text{Relevant}] | \cdots)$ 决定是否采纳。

### 2.9 GraphRAG 的社区摘要

实体图 $G = (V, E)$，用 Leiden 算法做社区检测，得到簇 $\{C_1, \dots, C_K\}$。LLM 给每簇生成摘要 $S_k$。全局问题回答：

$$
\text{GlobalAnswer}(q) = \text{LLM}\left(q, \{S_k\}_{k=1}^{K}, \text{map-reduce}\right)
$$

Map-reduce：每社区摘要独立生成部分答案（map），再汇总（reduce）。

---

## 三、代码实现

代码均为示意 / 伪代码片段，完整 .py 文件将在 MD 审阅通过后生成。

### 3.1 分块器（递归 + 语义混合）

```python
from typing import List
import numpy as np

class RecursiveChunker:
    """递归字符切分器（仿 LangChain RecursiveCharacterTextSplitter）"""
    def __init__(self, separators=("\n\n", "\n", ". ", " "), chunk_size=512, overlap=64):
        self.separators = separators
        self.chunk_size = chunk_size
        self.overlap = overlap

    def split(self, text: str) -> List[str]:
        # 优先用第一个分隔符切，若块仍 > chunk_size 用下一个分隔符递归
        return self._split_text(text, 0)

    def _split_text(self, text: str, sep_idx: int) -> List[str]:
        if sep_idx >= len(self.separators) or len(text) <= self.chunk_size:
            # 直接按字符长度切，带 overlap
            return self._sliding_window(text)
        sep = self.separators[sep_idx]
        parts = text.split(sep)
        chunks, cur = [], ""
        for p in parts:
            candidate = (cur + sep + p) if cur else p
            if len(candidate) > self.chunk_size:
                if cur:
                    chunks.append(cur)
                # 递归切过大段
                chunks.extend(self._split_text(p, sep_idx + 1))
                cur = ""
            else:
                cur = candidate
        if cur:
            chunks.append(cur)
        return chunks

    def _sliding_window(self, text: str) -> List[str]:
        step = self.chunk_size - self.overlap
        return [text[i:i + self.chunk_size] for i in range(0, len(text), step)]
```

### 3.2 BM25 实现

```python
import math
from collections import Counter, defaultdict

class BM25:
    """经典 BM25 实现，OKAPI 形式"""
    def __init__(self, docs: List[List[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs = docs
        self.N = len(docs)
        self.avgdl = sum(len(d) for d in docs) / max(self.N, 1)
        # 词项 -> 包含该词的文档数 df
        self.df = defaultdict(int)
        for d in docs:
            for t in set(d):
                self.df[t] += 1
        # 每文档的词频
        self.tf = [Counter(d) for d in docs]

    def idf(self, t: str) -> float:
        n_t = self.df.get(t, 0)
        return math.log((self.N - n_t + 0.5) / (n_t + 0.5) + 1.0)  # +1 保证非负

    def score(self, query: List[str], doc_idx: int) -> float:
        s = 0.0
        d_len = len(self.docs[doc_idx])
        tf = self.tf[doc_idx]
        for t in query:
            f = tf.get(t, 0)
            if f == 0:
                continue
            denom = f + self.k1 * (1 - self.b + self.b * d_len / self.avgdl)
            s += self.idf(t) * (f * (self.k1 + 1)) / denom
        return s

    def search(self, query: List[str], topk: int = 5):
        scores = [(i, self.score(query, i)) for i in range(self.N)]
        scores.sort(key=lambda x: -x[1])
        return scores[:topk]
```

### 3.3 混合检索 + RRF 融合

```python
def reciprocal_rank_fusion(rankings: List[List[int]], k: int = 60, topk: int = 5):
    """
    rankings: 多个检索器的 doc id 排序列表
    返回融合后的 Top-k doc id
    """
    scores = defaultdict(float)
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] += 1.0 / (k + rank)
    fused = sorted(scores.items(), key=lambda x: -x[1])
    return [doc_id for doc_id, _ in fused[:topk]]

def hybrid_retrieve(query, dense_index, bm25, topk1=50, topk2=5):
    # 稠密检索
    q_emb = embed(query)
    dense_rank = dense_index.search(q_emb, topk1)            # [doc_id, ...]
    # BM25 检索
    bm25_rank = [doc_id for doc_id, _ in bm25.search(query_tokens(query), topk1)]
    # RRF 融合
    return reciprocal_rank_fusion([dense_rank, bm25_rank], k=60, topk=topk2)
```

### 3.4 Cross-Encoder 重排

```python
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

class CrossEncoderReranker:
    """Cross-Encoder 重排：query 与每个候选 doc 拼接送入 BERT"""
    def __init__(self, model_name="BAAI/bge-reranker-large", max_len=512):
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).eval()
        self.max_len = max_len

    @torch.no_grad()
    def rerank(self, query: str, docs: List[str], topk: int = 5) -> List[str]:
        pairs = [(query, d) for d in docs]
        inputs = self.tok(pairs, padding=True, truncation=True,
                          max_length=self.max_len, return_tensors="pt")
        outputs = self.model(**inputs)
        # 用 [CLS] 隐状态打分
        scores = outputs.last_hidden_state[:, 0, :].sum(dim=-1)  # 标量
        idx = torch.argsort(scores, descending=True)[:topk]
        return [docs[i] for i in idx.tolist()]

# 训练 cross-encoder（成对损失）
def train_reranker(model, pairs, epochs=3, margin=1.0, lr=2e-5):
    """
    pairs: List[(query, pos_doc, neg_doc)]
    """
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    for epoch in range(epochs):
        for q, d_pos, d_neg in pairs:
            s_pos = score(model, q, d_pos)
            s_neg = score(model, q, d_neg)
            # Bradley-Terry 损失
            loss = -F.log_softmax(torch.stack([s_pos, s_neg]), dim=0)[0]
            opt.zero_grad(); loss.backward(); opt.step()
```

### 3.5 HyDE 实现

```python
def hyde_retrieve(query, llm_generate, embed, vector_db, topk=3):
    """Hypothetical Document Embeddings"""
    # 1. 让 LLM 生成假设答案
    prompt = f"请简要回答以下问题（即使不确定也给出最可能的答案）：\n问题：{query}\n答案："
    hyp_doc = llm_generate(prompt, max_tokens=256)
    # 2. 用假设答案的 embedding 检索（而不是 query 本身）
    hyp_emb = embed(hyp_doc)
    retrieved = vector_db.search(hyp_emb, topk=topk)
    return retrieved, hyp_doc
```

### 3.6 Self-RAG 简化循环

```python
def self_rag_generate(query, llm_generate, retrieve_fn, max_steps=6, tau_retrieve=0.5):
    """
    Self-RAG 简化版：用规则模拟反思 token 决策
    """
    context = []
    answer = ""
    for step in range(max_steps):
        # 1. 判断是否需要检索（简化：首次必检，后续根据答案置信度）
        if step == 0 or low_confidence(answer):
            docs = retrieve_fn(query if not answer else (query + " " + answer), topk=3)
            # 2. 判断检索结果是否相关（用 LLM 打 [Relevant]/[NoSupport]）
            relevant = [d for d in docs if is_relevant(query, d)]
            if not relevant:
                # 无支持，依靠参数知识继续生成
                context = []
            else:
                context = relevant
        # 3. 生成下一片段（条件于 context 与已生成内容）
        chunk = llm_generate(build_prompt(query, context, answer), max_tokens=64)
        answer += chunk
        # 4. 自我评估答案是否被支持（[Useful] / [Partially Support]）
        if is_fully_supported(answer, context):
            break
    return answer
```

### 3.7 RAG 评估（Ragas 风格）

```python
def faithfulness(answer: str, contexts: List[str], llm_judge) -> float:
    """
    Faithfulness：答案中的陈述是否都能在 contexts 中找到支持
    """
    # 1. 拆分答案为原子陈述
    statements = llm_judge.extract_statements(answer)
    if not statements:
        return 1.0
    # 2. 逐条判断是否有 context 支持
    supported = 0
    for st in statements:
        if llm_judge.is_supported(st, contexts):
            supported += 1
    return supported / len(statements)

def answer_relevancy(query: str, answer: str, llm_judge) -> float:
    """
    Answer Relevancy：让 LLM 从答案反推问题，与原问题算相似度
    """
    reverse_questions = llm_judge.reverse_questions(answer, n=3)
    sims = [cosine_sim(embed(query), embed(rq)) for rq in reverse_questions]
    return sum(sims) / len(sims)

def context_precision(query: str, contexts: List[str], llm_judge) -> float:
    """
    Context Precision：Top-k 检索结果中相关项的排名加权
    """
    # 1: relevant, 0: not
    relevances = [1 if llm_judge.is_relevant(query, c) else 0 for c in contexts]
    # Precision@k 的加权平均（靠前的相关项贡献大）
    precisions, hits = [], 0
    for i, rel in enumerate(relevances, 1):
        if rel:
            hits += 1
            precisions.append(hits / i)
    return sum(precisions) / max(hits, 1)

def context_recall(query: str, ground_truth: str, contexts: List[str], llm_judge) -> float:
    """
    Context Recall：ground truth 中的陈述是否都被 contexts 覆盖
    """
    gt_statements = llm_judge.extract_statements(ground_truth)
    covered = sum(1 for s in gt_statements if llm_judge.is_supported(s, contexts))
    return covered / max(len(gt_statements), 1)
```

---

## 四、可视化说明

### 4.1 完整 RAG 流水线

```
┌─────────────────────────── 离线索引 ───────────────────────────┐
│  PDF/HTML/Markdown                                          │
│      │                                                       │
│      ▼                                                       │
│  清洗 + 元数据抽取                                          │
│      │                                                       │
│      ▼                                                       │
│  RecursiveChunker(chunk=512, overlap=64)                     │
│      │                                                       │
│      ├──> Embedding 模型 (BGE-large)                         │
│      │       │                                               │
│      │       ▼                                               │
│      │   向量 [768 维] ──> Milvus (HNSW, M=16, efC=200)       │
│      │                                                       │
│      └──> 原文 + 元数据 ──> 关系库 (Postgres)                │
└──────────────────────────────────────────────────────────────┘

┌─────────────────────────── 在线检索 ───────────────────────────┐
│  Query: "GPT-4 在 MMLU 上的分数是多少？"                     │
│      │                                                       │
│      ▼                                                       │
│  查询改写（LLM）: "GPT-4 MMLU 成绩" / "MMLU GPT-4 benchmark" │
│      │                                                       │
│      ├──> 稠密检索（BGE embedding + HNSW）Top-50             │
│      │                                                       │
│      ├──> BM25 检索 (Elasticsearch) Top-50                   │
│      │                                                       │
│      ▼                                                       │
│  RRF 融合 → Top-100 候选                                     │
│      │                                                       │
│      ▼                                                       │
│  Cross-Encoder (bge-reranker) 重排 → Top-5                  │
│      │                                                       │
│      ▼                                                       │
│  上下文组装 + 引用编号                                       │
└──────────────────────────────────────────────────────────────┘

┌─────────────────────────── 生成 ───────────────────────────────┐
│  System: "你是严谨助手，仅依据给定资料回答..."                │
│  Context: [1] ... [2] ... [3] ...                            │
│  Question: ...                                               │
│      │                                                       │
│      ▼                                                       │
│  LLM 生成 + 引用标注                                         │
│      │                                                       │
│      ▼                                                       │
│  答案: "GPT-4 在 MMLU 上取得 86.4 分[1][2]..."               │
└──────────────────────────────────────────────────────────────┘
```

### 4.2 朴素 vs 进阶 RAG 检索过程对比

```
【朴素 RAG】                  【进阶 RAG】
   q                            q
   │                            │
   ▼                            ▼
   embed(q)                   查询改写 (MultiQuery)
   │                            │
   │                            ├──> q1 → 检索 → Top-50
   │                            ├──> q2 → 检索 → Top-50
   │                            └──> q3 → 检索 → Top-50
   │                                                         │
   │                            RRF 融合 → Top-100
   │                            │
   ▼                            ▼
   Top-3 直接喂 LLM            Cross-Encoder 重排 → Top-3
   │                            │
   ▼                            ▼
   LLM 生成                     LLM 生成 + 引用
```

### 4.3 Self-RAG 反思循环

```
       ┌─────────────────┐
       │ 用户 Query      │
       └────────┬────────┘
                ▼
       ┌─────────────────┐
       │ [Retrieve]?     │ ←── LLM 预测是否需要检索
       └──┬──────────┬───┘
        是│          │否
          ▼          ▼
   ┌──────────┐  ┌──────────────┐
   │ 检索 Top-k│  │ 直接用参数知识│
   └─────┬────┘  └──────┬───────┘
         ▼              │
   ┌──────────────┐     │
   │ [Relevant]?  │     │
   └─┬────────┬───┘     │
   是│        │否       │
     ▼        ▼         │
  喂入上下文  丢弃      │
     │                  │
     ▼                  ▼
   ┌────────────────────────┐
   │  生成下一 token 片段   │
   └────────────┬───────────┘
                ▼
   ┌────────────────────────┐
   │ [Fully Supported]?     │
   └─┬───────────────┬──────┘
   是│               │否
     ▼               ▼
   输出答案     修正 / 再检索
```

### 4.4 HNSW 多层图结构

```
Layer 2 (稀疏):     A ──────────────────── Z
                    │                      │
Layer 1 (中等):     A ──── C ──── F ──── Z
                    │      │      │      │
Layer 0 (密集):     A─B─C─D─E─F─G─H─I─J─K─...─Z

查询路径：从顶层 A 出发，贪心走向 Z，下降到 Layer 0 精细搜索
```

---

## 五、常见问题与陷阱

1. **chunk size 与 embedding 模型不匹配**：BGE-large 训练于 512 token，若 chunk 设为 2048 会触发截断，丢失信息。**对策**：参考模型的 `max_seq_length`，并做压力测试。

2. **未做查询改写，长问题检索失败**：用户问题"我上次说的那个 bug 现在怎么样了"包含指代，直接 embedding 检索效果差。**对策**：先用 LLM 改写为独立问题（"X 项目中 issue #123 的当前状态"）。

3. **embedding 与生成器语言不匹配**：用英文 embedding 检索中文文档，召回率会断崖式下降。**对策**：用多语言 embedding（BGE-M3、multilingual-E5）或对 query/doc 双向翻译对齐。

4. **忽略文档元数据过滤**：用户问"2024 年财报"，检索却返回 2019 年文档。**对策**：在向量库中存 `date`、`source` 等元数据，检索时做标量过滤（pre-filter 优于 post-filter）。

5. **重排后丢失多样性**：Cross-Encoder 把 Top-100 重排为高度相似的内容。**对策**：MMR（Maximal Marginal Relevance）后处理：$d^* = \arg\max_d \lambda \text{sim}(q, d) - (1-\lambda) \max_{d' \in S} \text{sim}(d, d')$。

6. **上下文过长导致 LLM "中段遗忘" (Lost in the Middle, Liu et al. 2023)**：长上下文中，中间位置信息被忽略。**对策**：限制 Top-k 数量（3-5），或把最相关文档放在 prompt 首尾。

7. **检索结果未做去重与归并**：父子文档检索可能返回同段不同切片。**对策**：按 doc_id 去重，必要时合并相邻 chunk。

8. **RAG 评估只用 LLM-judge，未做人工校验**：LLM-judge 有系统性偏差（偏向长答案、自家风格）。**对策**：保留小规模人工评估作为校准锚点。

9. **Self-RAG 训练数据稀缺**：反思 token 难以大规模标注。**对策**：用规则启发式 + GPT-4 蒸馏 + 人工抽检三步法。

10. **GraphRAG 实体抽取成本爆炸**：长文档 LLM 抽取实体耗费大量 token。**对策**：分批抽取 + 缓存 + 轻量 NER 模型预筛。

---

## 六、实践练习

完成以下练习巩固所学内容：

1. **BM25 与稠密检索对比**（🟢入门）：用 `beir` 数据集（如 NFCorpus）分别跑 BM25 与 BGE 稠密检索，计算 NDCG@10，观察稀疏与稠密各自擅长的查询类型。

2. **混合检索 + Cross-Encoder 重排流水线**（🟡进阶）：用 LangChain 或自己实现 RRF 融合的混合检索，接 bge-reranker-large，在 HotpotQA 上对比召回率与最终答案 F1，分析重排带来的增益。

3. **HyDE 与 Self-RAG 简化实现**（🔴高级）：实现 HyDE 与一个规则版的 Self-RAG（用置信度阈值代替反思 token），在 TriviaQA 与开放式问题上对比；分析何时检索反而有害。

4. **Ragas 评估与故障归因**（⚫专家）：用 Ragas 框架对你自建的 RAG 系统做完整评估（Faithfulness / Answer Relevancy / Context Precision / Recall），对低分样本做归因分析（检索失败 / 上下文噪声 / 生成不忠实），并对应改进。

---

## 七、小结

本节核心要点：
- RAG 是模块化流水线：**索引 → 检索 → 生成**，每阶段都有大量工程权衡
- **分块策略**决定检索粒度，应与 embedding 模型最优输入长度对齐
- **向量库索引**（HNSW / IVF / PQ / DiskANN）在召回率、内存、查询延迟间权衡
- **混合检索**（BM25 + 稠密）+ **Cross-Encoder 重排**是工业级 RAG 的标准两阶段架构
- 高级范式（HyDE / Self-RAG / GraphRAG / 自适应检索）针对朴素 RAG 的具体失败模式
- **Ragas 指标**（Faithfulness / Context Recall / Precision / Answer Relevancy）从检索与生成两端量化质量
- **联合训练**（RA-DIT / Self-RAG）能进一步打破"检索器-生成器"解耦的瓶颈

---

## 八、扩展阅读

- 📄 **论文**：[Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401) - Lewis et al. 2020，RAG 原始论文
- 📄 **论文**：[Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection](https://arxiv.org/abs/2310.11511) - Asai et al. 2023
- 📄 **论文**：[Active Retrieval Augmented Generation (FLARE)](https://arxiv.org/abs/2305.06983) - Jiang et al. 2023
- 📄 **论文**：[Precise Zero-Shot Dense Retrieval without Relevance Labels (HyDE)](https://arxiv.org/abs/2212.10496) - Gao et al. 2022
- 📄 **论文**：[GraphRAG: From Local to Global](https://arxiv.org/abs/2404.16130) - Edge et al. 2024
- 📄 **论文**：[RAPTOR: Recursive Abstractive Processing for Tree-Organized Retrieval](https://arxiv.org/abs/2401.18059) - Sarthi et al. 2024
- 📄 **论文**：[RA-DIT: Retrieval-Augmented Dual Instruction Tuning](https://arxiv.org/abs/2310.14713) - Lin et al. 2023
- 📄 **论文**：[ColBERT: Efficient and Effective Passage Search via Contextualized Late Interaction](https://arxiv.org/abs/2004.12832) - Khattab & Zaharia 2020
- 📄 **论文**：[Lost in the Middle: How Language Models Use Long Contexts](https://arxiv.org/abs/2307.03172) - Liu et al. 2023
- 📄 **综述**：[Retrieval-Augmented Generation for Large Language Models: A Survey](https://arxiv.org/abs/2312.10997) - Gao et al. 2024
- 📄 **论文**：[Adaptive-RAG: Learning to Adapt Retrieval-Augmented LLMs](https://arxiv.org/abs/2406.03788) - Jeong et al. 2024
- 📖 **工具**：[Ragas 框架](https://github.com/explodinggradients/ragas) - RAG 评估
- 🔗 **资源**：[FAISS 文档](https://faiss.ai/) / [Milvus 文档](https://milvus.io/docs) / [BGE 模型](https://huggingface.co/BAAI)
- ➡️ **下一节**：[Agent 与工具调用](./12-Agent与工具调用.md)
