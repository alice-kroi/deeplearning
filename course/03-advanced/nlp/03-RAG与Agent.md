---
title: "RAG与Agent"
module: "nlp"
stage: "advanced"
difficulty: "高级"
duration: "2小时"
prerequisites: ["大语言模型", "词嵌入与分词", "向量检索基础"]
learning_objectives:
  - "理解 RAG（检索增强生成）的动机与流程"
  - "掌握向量检索（embedding + 相似度）的工作原理"
  - "理解 Agent 与 ReAct（Reasoning + Acting）框架"
  - "实现简化版 RAG 流程与 ReAct 风格 Agent demo"
status: "未开始"
created_at: "2026-08-08"
---

# RAG与Agent

> 难度：高级 | 时长：2小时 | 状态：未开始

## 学习目标

完成本课程后，你将能够：
1. 解释 RAG 如何通过检索外部知识缓解 LLM 的幻觉与知识滞后
2. 实现简化版向量检索（embedding + 余弦相似度 + Top-k）
3. 描述 Agent 的"思考-行动-观察"循环与 ReAct 框架
4. 实现一个基于规则的 ReAct 风格 Agent demo

## 前置知识

- 大语言模型基础
- 词嵌入与相似度
- Prompt 工程

---

## 一、概念讲解

**RAG（Retrieval-Augmented Generation，检索增强生成）** 与 **Agent** 是 LLM 落地应用的两大范式。RAG 通过检索外部知识库为模型提供事实依据；Agent 让模型能调用工具、规划行动解决复杂任务。

### 1.1 RAG 动机

LLM 存在两大问题：

- **幻觉**：生成看似合理但错误的内容
- **知识滞后**：训练后无法获取新信息
- **领域知识不足**：通用模型对垂直领域了解有限

RAG 的思路：在生成前先从知识库检索相关文档，作为上下文喂给模型，让生成"有据可依"。

### 1.2 RAG 流程

```
用户查询 q
   │
   ├──> 查询编码：emb(q)
   │
   ├──> 向量检索：从知识库找 Top-k 相似文档
   │
   ├──> 拼接 Prompt：[检索文档] + [问题]
   │
   └──> LLM 生成答案
```

**关键组件**：

- **文档切分**：把长文档切成 chunk（如 500 字一段）
- **Embedding 模型**：把文本编码为向量（如 BGE、text-embedding-ada-002）
- **向量数据库**：存储文档向量，支持高效最近邻搜索（FAISS、Milvus）
- **重排序（Rerank）**：对检索结果用更精细模型重排

### 1.3 Agent 与 ReAct

**Agent** 让 LLM 不仅能生成文本，还能**调用工具**（搜索、计算、API）完成多步任务。

**ReAct 框架**（Yao et al., 2022）把推理与行动交织：

```
Thought: 我需要先查询天气
Action: search_weather("北京")
Observation: 晴，25度
Thought: 现在我可以回答用户了
Action: finish("北京今天晴，25度")
```

每个循环包含：

1. **Thought**：模型思考下一步该做什么
2. **Action**：调用某个工具
3. **Observation**：获取工具返回结果
4. 重复直到 `finish`

### 1.4 RAG vs 微调

| 维度 | RAG | 微调 |
|------|-----|------|
| 知识更新 | 即时（更新知识库） | 需重新训练 |
| 计算成本 | 低（只检索） | 高（训练） |
| 适合 | 事实型问答 | 风格/能力学习 |
| 可解释性 | 高（可引用来源） | 低 |

---

## 二、数学原理

**向量检索**：给定查询向量 $q$ 与文档向量库 $D = \{d_1, \dots, d_N\}$，找最相似的 $k$ 个：

$$
\text{sim}(q, d_i) = \frac{q \cdot d_i}{\|q\| \|d_i\|}
$$

返回 $\text{argtopk}_i \, \text{sim}(q, d_i)$。

**Embedding 训练**（对比学习）：让正样本对（query 与相关文档）相似度高，负样本对相似度低：

$$
\mathcal{L} = -\log \frac{\exp(\text{sim}(q, d^+)/\tau)}{\exp(\text{sim}(q, d^+)/\tau) + \sum_i \exp(\text{sim}(q, d^-_i)/\tau)}
$$

**RAG 生成概率**：

$$
P(y | q) = P(y | q, \text{retrieve}(q)) \approx P_{\text{LLM}}(y | \text{prompt}(q, D_{\text{topk}}))
$$

**Agent 决策**：把历史 Thought-Action-Observation 序列作为上下文，让 LLM 预测下一个 Action：

$$
a_t = \text{LLM}(\text{prompt}(q, h_1, a_1, o_1, \dots, h_{t-1}, a_{t-1}, o_{t-1}))
$$

---

## 三、代码实现

完整代码见 `03-RAG与Agent.py`。核心片段：

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

# 简化版 Embedding 模型：把 token id 序列编码为向量
class TinyEmbedder(nn.Module):
    def __init__(self, vocab_size, embed_dim):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, embed_dim)
        self.proj = nn.Linear(embed_dim, embed_dim)

    def forward(self, token_ids):
        # 平均池化 + 投影
        x = self.emb(token_ids).mean(dim=1)
        return self.proj(x)

# 向量检索
def retrieve(query_emb, doc_embs, topk=2):
    sims = F.cosine_similarity(query_emb, doc_embs)
    vals, idx = sims.topk(topk)
    return idx.tolist(), sims.tolist()

# RAG 流程
def rag_answer(query, knowledge_base, embedder, llm_generate):
    # 1. 编码查询
    q_emb = embedder(query)
    # 2. 检索 Top-k
    idx, _ = retrieve(q_emb, knowledge_base['embs'], topk=2)
    # 3. 拼接 prompt
    docs = [knowledge_base['docs'][i] for i in idx]
    prompt = f"参考文档: {docs}\n问题: {query}\n答案:"
    # 4. LLM 生成
    return llm_generate(prompt)

# ReAct Agent
def react_agent(query, tools, max_steps=5):
    history = []
    for step in range(max_steps):
        # LLM 根据历史思考下一步
        thought, action = llm_plan(query, history)
        if action['name'] == 'finish':
            return action['answer']
        # 执行工具
        obs = tools[action['name']](action['args'])
        history.append((thought, action, obs))
    return "达到最大步数"
```

**代码讲解**：
- `TinyEmbedder`：用平均池化把变长序列编码为定长向量
- `retrieve`：用余弦相似度找 Top-k 文档
- `rag_answer`：完整 RAG 流程：编码-检索-拼接-生成
- `react_agent`：Agent 循环：思考-行动-观察，直到 finish

---

## 四、可视化说明

```
RAG 流程：
  用户问题: "GPT-4 是哪一年发布的？"
       │
       ├──> Embedder ──> 查询向量 q
       │
       ├──> 向量数据库（文档库）
       │     doc1: "GPT-4 于 2023 年 3 月发布..."
       │     doc2: "BERT 于 2018 年发布..."
       │     doc3: "GPT-3 于 2020 年发布..."
       │
       ├──> 检索 Top-2: [doc1, doc3]
       │
       ├──> 拼 Prompt:
       │     "参考: doc1, doc3
       │      问题: GPT-4 是哪一年发布的？"
       │
       └──> LLM ──> "GPT-4 于 2023 年 3 月发布"

ReAct Agent 流程：
  问题: 北京明天会下雨吗？
  ┌──────────────────────────────────────┐
  │ Thought: 我需要查询北京天气           │
  │ Action:  weather("北京")              │
  │ Observation: 晴，20度                 │
  ├──────────────────────────────────────┤
  │ Thought: 已经知道天气，可以回答       │
  │ Action:  finish("北京明天晴，20度")   │
  └──────────────────────────────────────┘
```

---

## 五、常见问题与陷阱

1. **chunk 切分不当**：太大检索不准，太小信息不全；常用 200-500 字 + 重叠
2. **embedding 模型与 LLM 不匹配**：用中文 embedding 处理中文文档，避免跨语言损失
3. **检索结果未去重**：相似文档可能重复，需去重或多样性约束
4. **Agent 陷入死循环**：需设最大步数与终止条件
5. **工具调用格式错误**：LLM 输出的 Action 需严格解析，可用 JSON 格式约束

---

## 六、实践练习

完成以下练习巩固所学内容：

1. **向量检索实现**（🟢入门）：用合成文档实现 embedding + 余弦相似度检索，验证能找到相关文档。
2. **RAG 流程**（🟡进阶）：用规则"生成器"模拟 LLM，实现完整 RAG 流程并测试问答。
3. **ReAct Agent**（🔴高级）：实现一个能调用"计算器"和"搜索"工具的 ReAct Agent，解决多步推理问题。

---

## 七、小结

本节核心要点：
- RAG 通过检索外部知识为 LLM 提供事实依据，缓解幻觉与知识滞后
- 核心流程：查询编码 → 向量检索 → 拼接 prompt → LLM 生成
- Agent 让 LLM 能调用工具，ReAct 框架把推理与行动交织
- RAG 适合事实更新，微调适合能力/风格学习

---

## 八、扩展阅读

- 📄 **论文**：[Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401) - RAG 原始论文
- 📄 **论文**：[ReAct: Synergizing Reasoning and Acting in Language Models](https://arxiv.org/abs/2210.03629) - ReAct 框架
- 📖 **博客**：[LangChain 文档](https://python.langchain.com/) - RAG 与 Agent 工程框架
- 📄 **论文**：[Toolformer](https://arxiv.org/abs/2302.04761) - LLM 自学使用工具
- ➡️ **下一节**：[目标检测](../cv/01-目标检测.md)
