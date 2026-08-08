# -*- coding: utf-8 -*-
"""
RAG进阶 - 可运行代码演示
包含：分块策略、简易MLP稠密Embedding、L2/余弦/点积相似度、
      暴力k-NN+近似图近邻检索(类HNSW示意)、BM25稀疏检索、
      RRF混合检索、Cross-Encoder重排、HyDE、Self-RAG、Ragas评估
"""
import math
import re
import time
import random
import json
from collections import Counter, defaultdict
from typing import List, Dict, Tuple, Callable, Any
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# (a) 简易分块器（大小/重叠可配置 + 递归分隔符）
# ============================================================
class RecursiveChunker:
    """
    递归字符切分器（仿 LangChain RecursiveCharacterTextSplitter）
    按分隔符优先级 ["\\n\\n", "\\n", ". ", " "] 递归切，
    若仍过大则按字符长度滑动窗口(带overlap)。
    """
    def __init__(self, separators=("\n\n", "\n", ". ", " "),
                 chunk_size=128, overlap=16):
        self.separators = separators
        self.chunk_size = chunk_size
        self.overlap = overlap

    def split(self, text: str) -> List[str]:
        return self._split_text(text, 0)

    def _split_text(self, text: str, sep_idx: int) -> List[str]:
        if sep_idx >= len(self.separators) or len(text) <= self.chunk_size:
            return self._sliding_window(text)
        sep = self.separators[sep_idx]
        parts = text.split(sep)
        chunks, cur = [], ""
        for p in parts:
            candidate = (cur + sep + p) if cur else p
            if len(candidate) > self.chunk_size:
                if cur:
                    chunks.append(cur)
                chunks.extend(self._split_text(p, sep_idx + 1))
                cur = ""
            else:
                cur = candidate
        if cur:
            chunks.append(cur)
        return chunks

    def _sliding_window(self, text: str) -> List[str]:
        if len(text) <= self.chunk_size:
            return [text] if text else []
        step = self.chunk_size - self.overlap
        out = []
        for i in range(0, len(text), step):
            piece = text[i:i + self.chunk_size]
            if piece:
                out.append(piece)
        return out


# ============================================================
# (b) 简易稠密 Embedding（小 MLP 演示，纯字符级→向量）
# ============================================================
class ToyEmbedding(nn.Module):
    """
    玩具Embedding：把文本字符one-hot编码送入2层MLP得到d维句向量。
    仅用于教学演示，不用sentence_transformers。
    """
    def __init__(self, vocab_size=128, hidden=128, dim=64, max_chars=64):
        super().__init__()
        self.vocab_size = vocab_size
        self.max_chars = max_chars
        self.encoder = nn.Sequential(
            nn.Linear(vocab_size * max_chars, hidden),
            nn.ReLU(),
            nn.Linear(hidden, dim),
        )
        for p in self.parameters():
            nn.init.normal_(p, std=0.05)

    def _text_to_vec(self, text: str) -> np.ndarray:
        arr = np.zeros((self.max_chars, self.vocab_size), dtype=np.float32)
        for i, ch in enumerate(text[:self.max_chars]):
            arr[i, ord(ch) % self.vocab_size] = 1.0
        return arr.reshape(-1)

    def forward(self, texts: List[str]) -> torch.Tensor:
        batch = np.stack([self._text_to_vec(t) for t in texts])
        with torch.no_grad():
            x = torch.from_numpy(batch)
            emb = self.encoder(x)
            emb = F.normalize(emb, p=2, dim=-1)
        return emb.numpy()

    def __call__(self, texts):
        if isinstance(texts, str):
            return self.forward([texts])[0]
        return self.forward(texts)


# ============================================================
# (c) 向量相似度：L2 / 余弦 / 点积
# ============================================================
def l2_distance(q: np.ndarray, docs: np.ndarray) -> np.ndarray:
    diff = docs - q[None, :]
    return np.sqrt((diff ** 2).sum(axis=-1))


def cosine_similarity(q: np.ndarray, docs: np.ndarray) -> np.ndarray:
    qn = q / (np.linalg.norm(q) + 1e-12)
    dn = docs / (np.linalg.norm(docs, axis=-1, keepdims=True) + 1e-12)
    return (qn[None, :] * dn).sum(axis=-1)


def dot_product(q: np.ndarray, docs: np.ndarray) -> np.ndarray:
    return docs @ q


def brute_knn(q: np.ndarray, docs: np.ndarray, k: int,
              metric: str = "cosine") -> Tuple[List[int], List[float]]:
    """暴力k-NN基线"""
    if metric == "cosine":
        scores = cosine_similarity(q, docs)
        idx = np.argsort(-scores)[:k]
    elif metric == "dot":
        scores = dot_product(q, docs)
        idx = np.argsort(-scores)[:k]
    elif metric == "l2":
        dists = l2_distance(q, docs)
        idx = np.argsort(dists)[:k]
        scores = -dists
    else:
        raise ValueError(f"未知metric={metric}")
    return idx.tolist(), [float(scores[i]) for i in idx]


# ============================================================
# (d) 简易 HNSW 风格图近邻检索（对比暴力kNN）
# ============================================================
class SimpleGraphANN:
    """
    简化版单层图ANN（HNSW精神的极简版）：
    - 构建：随机选M个邻居连边（加一些近邻保证图连通性）
    - 查询：从入口节点贪心游走，找局部最优Top-k
    仅演示召回率/速度 vs 暴力kNN 的权衡，非完整HNSW实现。
    """
    def __init__(self, docs_emb: np.ndarray, M: int = 6):
        self.N, self.D = docs_emb.shape
        self.docs = docs_emb
        self.M = M
        self.adj = [[] for _ in range(self.N)]
        self._build()

    def _build(self):
        # 基础：每个点随机连M条边
        for i in range(self.N):
            others = [j for j in range(self.N) if j != i]
            picks = np.random.choice(others, size=min(self.M, len(others)), replace=False)
            for j in picks:
                if j not in self.adj[i]:
                    self.adj[i].append(j)
                    if i not in self.adj[j]:
                        self.adj[j].append(i)
        # 再加2条近邻边保证图质量（用采样避免O(N^2)）
        sample_size = min(200, self.N)
        for i in range(self.N):
            sample = np.random.choice(self.N, size=sample_size, replace=False)
            sims = cosine_similarity(self.docs[i], self.docs[sample])
            order = np.argsort(-sims)[:3]
            for o in order:
                j = sample[o]
                if i != j and j not in self.adj[i]:
                    self.adj[i].append(j)
                    self.adj[j].append(i)

    def search(self, q: np.ndarray, k: int, ef: int = 20,
               max_steps: int = 30) -> Tuple[List[int], List[float]]:
        # 从ef个随机入口出发，贪心游走
        visited = set()
        frontier = list(np.random.choice(self.N, size=min(ef, self.N), replace=False))
        for _ in range(max_steps):
            new_frontier = set(frontier)
            for u in frontier:
                if u in visited:
                    continue
                visited.add(u)
                for v in self.adj[u]:
                    new_frontier.add(v)
            # 保留最近ef个
            all_nodes = list(new_frontier)
            sims = cosine_similarity(q, self.docs[all_nodes])
            order = np.argsort(-sims)[:ef]
            new_f = [all_nodes[o] for o in order]
            if set(new_f) == set(frontier):
                break
            frontier = new_f
        # 返回frontier中top-k
        sims = cosine_similarity(q, self.docs[frontier])
        order = np.argsort(-sims)[:k]
        idx = [frontier[o] for o in order]
        return idx, [float(cosine_similarity(q, self.docs[[i]])[0]) for i in idx]


# ============================================================
# (e) BM25 稀疏检索实现
# ============================================================
class BM25:
    """经典 BM25 OKAPI 实现"""
    def __init__(self, docs_tokens: List[List[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs = docs_tokens
        self.N = len(docs_tokens)
        self.avgdl = sum(len(d) for d in docs_tokens) / max(self.N, 1)
        self.df = defaultdict(int)
        for d in docs_tokens:
            for t in set(d):
                self.df[t] += 1
        self.tf = [Counter(d) for d in docs_tokens]

    def idf(self, t: str) -> float:
        n_t = self.df.get(t, 0)
        return math.log((self.N - n_t + 0.5) / (n_t + 0.5) + 1.0)

    def score(self, query_tokens: List[str], doc_idx: int) -> float:
        s = 0.0
        d_len = len(self.docs[doc_idx])
        tf = self.tf[doc_idx]
        for t in query_tokens:
            f = tf.get(t, 0)
            if f == 0:
                continue
            denom = f + self.k1 * (1 - self.b + self.b * d_len / max(self.avgdl, 1e-9))
            s += self.idf(t) * (f * (self.k1 + 1)) / denom
        return s

    def search(self, query_tokens: List[str], topk: int = 5):
        scores = [(i, self.score(query_tokens, i)) for i in range(self.N)]
        scores.sort(key=lambda x: -x[1])
        return scores[:topk]


def simple_tokenize(text: str) -> List[str]:
    """简单分词：按非字母数字切 + 小写（中英文混合粗略版）"""
    text = text.lower()
    return re.findall(r"[\u4e00-\u9fff]+|[a-z0-9]+", text)


# ============================================================
# (f) 混合检索 + RRF 融合
# ============================================================
def reciprocal_rank_fusion(rankings: List[List[int]], k: int = 60,
                           topk: int = 5) -> List[int]:
    scores = defaultdict(float)
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] += 1.0 / (k + rank)
    fused = sorted(scores.items(), key=lambda x: -x[1])
    return [doc_id for doc_id, _ in fused[:topk]]


# ============================================================
# (g) Cross-Encoder 重排序（简化版 MLP 打分）
# ============================================================
class ToyCrossEncoder(nn.Module):
    """
    玩具Cross-Encoder：拼接query+doc字符bag-of-words特征，
    用小MLP输出相关性分数。仅作教学演示。
    """
    def __init__(self, vocab_size=128, hidden=128):
        super().__init__()
        self.vocab_size = vocab_size
        self.net = nn.Sequential(
            nn.Linear(vocab_size * 2, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Linear(hidden // 2, 1),
        )
        for p in self.parameters():
            nn.init.normal_(p, std=0.05)

    def _bow(self, text: str) -> np.ndarray:
        v = np.zeros(self.vocab_size, dtype=np.float32)
        for ch in text:
            v[ord(ch) % self.vocab_size] += 1.0
        norm = np.linalg.norm(v) + 1e-9
        return v / norm

    def score_pair(self, query: str, doc: str) -> float:
        qv = self._bow(query)
        dv = self._bow(doc)
        feat = np.concatenate([qv, dv])
        with torch.no_grad():
            x = torch.from_numpy(feat).unsqueeze(0)
            s = self.net(x).item()
        return s + 0.05 * len(set(query) & set(doc))  # 加少量字符重叠启发

    def rerank(self, query: str, docs: List[str], topk: int = 5
                ) -> Tuple[List[int], List[float]]:
        scores = [self.score_pair(query, d) for d in docs]
        order = sorted(range(len(docs)), key=lambda i: -scores[i])[:topk]
        return order, [scores[i] for i in order]


# ============================================================
# (h) HyDE：假设答案嵌入检索
# ============================================================
def mock_llm_hypo_answer(query: str) -> str:
    """
    规则模拟LLM生成"假设答案"：
    把query的关键词扩展、加入一些常见主题词。
    """
    q_tokens = simple_tokenize(query)
    themes = {
        "transformer": "基于自注意力机制的深度神经网络架构，广泛用于自然语言处理。",
        "gpt": "OpenAI开发的生成式预训练Transformer模型，擅长文本生成与对话。",
        "rag": "检索增强生成技术，结合外部知识库检索与大语言模型生成。",
        "bert": "双向编码器表示，基于Transformer的预训练语言模型。",
        "attention": "注意力机制，使模型能关注输入中的相关部分。",
    }
    added = []
    for t in q_tokens:
        for kw, desc in themes.items():
            if kw in t.lower():
                added.append(desc)
    hypo = " ".join(added) if added else f"关于 {query} 的文档，通常包含定义、原理、应用案例等。"
    return hypo


# ============================================================
# (i) Self-RAG 判断：规则版（检索触发、相关性判断、支持度）
# ============================================================
class RuleBasedSelfRAG:
    """
    Self-RAG规则版：
    - [Retrieve]判断：query含特定关键词(人名/地名/事实词)触发检索
    - [Relevant]判断：doc与query字符重叠度阈值
    - [Fully Supported]判断：答案的token比例来自context
    """
    def __init__(self):
        self.retrieve_keywords = {"谁", "多少", "哪", "什么", "何时", "何地",
                                  "分数", "人口", "首都", "定义", "原理"}

    def should_retrieve(self, query: str) -> bool:
        if len(query) < 5:
            return False
        return any(kw in query for kw in self.retrieve_keywords)

    def is_relevant(self, query: str, doc: str, threshold: float = 0.05) -> bool:
        q_tokens = set(simple_tokenize(query))
        d_tokens = set(simple_tokenize(doc))
        if not q_tokens:
            return False
        overlap = q_tokens & d_tokens
        return len(overlap) / max(len(q_tokens), 1) >= threshold

    def faithfulness(self, answer: str, contexts: List[str]) -> float:
        a_tokens = simple_tokenize(answer)
        c_tokens = set()
        for c in contexts:
            c_tokens.update(simple_tokenize(c))
        if not a_tokens:
            return 1.0
        supported = sum(1 for t in a_tokens if t in c_tokens)
        return supported / len(a_tokens)

    def self_rag_generate(self, query: str, embed_fn: Callable,
                          doc_embs: np.ndarray, docs_text: List[str],
                          mock_llm: Callable) -> str:
        contexts = []
        # 1. 判断是否检索
        if self.should_retrieve(query):
            q_emb = embed_fn(query)
            idx, _ = brute_knn(q_emb, doc_embs, k=3, metric="cosine")
            # 2. 过滤相关
            contexts = [docs_text[i] for i in idx if self.is_relevant(query, docs_text[i])]
        # 3. 生成（规则mock LLM）
        answer = mock_llm(query, contexts)
        # 4. 评估忠实度，低则补充
        if contexts and self.faithfulness(answer, contexts) < 0.4:
            ctx_blend = " ".join(contexts)[:128]
            answer = answer + " [补充依据：" + ctx_blend + "]"
        return answer


# ============================================================
# (j) Ragas 风格评估：Context Precision + Faithfulness（规则版）
# ============================================================
class RagasLite:
    """
    Ragas轻量版，基于规则+字符串重叠代替LLM-judge：
    - Context Precision: Top-k中相关项的排名加权
    - Faithfulness: 答案陈述在contexts中的覆盖比例
    - Context Recall: ground truth陈述在contexts中的覆盖比例
    - Answer Relevancy: 答案→反推query与原query相似度(emb余弦)
    """
    def __init__(self, embed_fn: Callable):
        self.embed = embed_fn

    def _token_overlap(self, a: str, b: str) -> float:
        ta, tb = set(simple_tokenize(a)), set(simple_tokenize(b))
        if not ta or not tb:
            return 0.0
        return len(ta & tb) / max(len(ta), 1)

    def is_relevant(self, query: str, context: str) -> bool:
        return self._token_overlap(query, context) >= 0.1

    def is_supported(self, statement: str, contexts: List[str]) -> bool:
        return any(self._token_overlap(statement, c) >= 0.3 for c in contexts)

    def context_precision(self, query: str, contexts: List[str]) -> float:
        relevances = [1 if self.is_relevant(query, c) else 0 for c in contexts]
        precisions, hits = [], 0
        for i, rel in enumerate(relevances, 1):
            if rel:
                hits += 1
                precisions.append(hits / i)
        return sum(precisions) / max(hits, 1) if hits else 0.0

    def faithfulness(self, answer: str, contexts: List[str]) -> float:
        # 按标点拆成"原子陈述"
        stmts = re.split(r"[。，,.!?！？；;]", answer)
        stmts = [s.strip() for s in stmts if len(s.strip()) >= 2]
        if not stmts:
            return 1.0
        supported = sum(1 for s in stmts if self.is_supported(s, contexts))
        return supported / len(stmts)

    def context_recall(self, ground_truth: str, contexts: List[str]) -> float:
        stmts = re.split(r"[。，,.!?！？；;]", ground_truth)
        stmts = [s.strip() for s in stmts if len(s.strip()) >= 2]
        if not stmts:
            return 1.0
        covered = sum(1 for s in stmts if self.is_supported(s, contexts))
        return covered / len(stmts)

    def answer_relevancy(self, query: str, answer: str) -> float:
        qe = self.embed(query)
        ae = self.embed(answer)
        return float(cosine_similarity(qe, ae[None, :])[0])


# ============================================================
# 合成长文档数据集
# ============================================================
SYNTHETIC_DOCS = [
    "Transformer架构由Vaswani等人于2017年提出，核心是自注意力机制。"
    "它抛弃了循环结构，支持并行计算，成为GPT和BERT的基础。",
    "GPT系列是OpenAI开发的生成式预训练Transformer模型。"
    "GPT-3拥有1750亿参数，GPT-4支持多模态输入，广泛用于对话与写作。",
    "BERT是Google提出的双向编码器表示模型，采用掩码语言模型预训练。"
    "它在GLUE、SQuAD等NLP基准上取得了突破性成绩，擅长理解任务。",
    "RAG（检索增强生成）通过检索外部文档增强LLM生成能力。"
    "它分为索引、检索、生成三阶段，可减少事实幻觉、更新知识。",
    "注意力机制让模型动态加权输入的不同部分。"
    "缩放点积注意力公式为 Attention(Q,K,V)=softmax(QK^T/√d)V。",
    "位置编码为序列注入顺序信息。RoPE（旋转位置编码）通过旋转Q/K实现，"
    "具有良好的相对位置性质，是Llama等模型的首选。",
    "FlashAttention通过分块计算避免实例化完整n×n注意力矩阵，"
    "显存从O(n²)降至O(n)，同时利用HBM读写优化加速长序列训练。",
    "长上下文扩展技术包括位置插值(PI)、NTK-aware scaling、YaRN分段插值等，"
    "可将LLM的上下文窗口从4K扩展到128K甚至2M。",
    "BM25是经典稀疏检索算法，基于TF-IDF改进，加入词频饱和与文档长度归一化。"
    "BM25+稠密Embedding的混合检索是工业RAG系统的标准方案。",
    "Agent系统由规划、记忆、工具使用三要素组成。"
    "ReAct范式让LLM交替输出Thought和Action，结合工具反馈完成多步任务。",
]


def mock_llm_generate(query: str, contexts: List[str]) -> str:
    """规则mock LLM：基于contexts + query拼接生成回答"""
    if contexts:
        ctx_text = "；".join(contexts)[:200]
        q_tokens = simple_tokenize(query)
        relevant_parts = []
        for c in contexts:
            for t in q_tokens:
                if t and t in c:
                    start = max(0, c.find(t) - 20)
                    end = min(len(c), c.find(t) + 40)
                    relevant_parts.append(c[start:end])
                    break
        if relevant_parts:
            return "根据文档，" + " ".join(relevant_parts)
        return f"依据上下文：{ctx_text}"
    else:
        return f"关于「{query}」：（无外部资料，基于通用知识回答）这是一个常见话题。"


# ============================================================
# 主函数
# ============================================================
if __name__ == "__main__":
    print("#" * 60)
    print("#  RAG 进阶 —— 完整代码演示")
    print("#  纯PyTorch/NumPy实现，无faiss/transformers依赖")
    print("#" * 60)

    # ===== 准备数据集 =====
    raw_docs = SYNTHETIC_DOCS * 3  # 放大到30篇
    print(f"\n数据集：{len(raw_docs)} 篇合成文档")

    # ============================================================
    # (a) 简易分块
    # ============================================================
    print("\n" + "=" * 60)
    print("【(a) 分块策略：递归分隔符 + 滑动窗口】")
    print("=" * 60)
    chunker = RecursiveChunker(chunk_size=64, overlap=12)
    long_text = "\n\n".join(raw_docs[:3])
    chunks = chunker.split(long_text)
    print(f"原始长文本 {len(long_text)} 字符，切为 {len(chunks)} 个chunk：")
    for i, c in enumerate(chunks[:5]):
        print(f"  Chunk{i+1} [{len(c)}字]: {c[:40]}...")

    # 用chunk做"文档块"
    all_chunks: List[str] = []
    for d in raw_docs:
        all_chunks.extend(chunker.split(d))
    print(f"全库总chunk数：{len(all_chunks)}")

    # ============================================================
    # (b)(c) 稠密 Embedding + 相似度计算
    # ============================================================
    print("\n" + "=" * 60)
    print("【(b)(c) 简易稠密Embedding + L2/余弦/点积相似度】")
    print("=" * 60)
    torch.manual_seed(1)
    embedder = ToyEmbedding(vocab_size=128, hidden=96, dim=64, max_chars=64)
    embedder.eval()

    doc_embs = embedder(all_chunks)
    print(f"Embedding形状: {doc_embs.shape} (文档数 × 维度)")

    test_q = "Transformer自注意力机制的原理是什么？"
    q_emb = embedder(test_q)
    cos_sim = cosine_similarity(q_emb, doc_embs)
    l2_dist = l2_distance(q_emb, doc_embs)
    dot_sc = dot_product(q_emb, doc_embs)

    top_cos_idx = int(np.argmax(cos_sim))
    print(f"\n查询：{test_q}")
    print(f"余弦最相似 Chunk{top_cos_idx}：相似度={cos_sim[top_cos_idx]:.4f}")
    print(f"  内容：{all_chunks[top_cos_idx][:60]}...")
    print(f"  对应 L2距离={l2_dist[top_cos_idx]:.3f}, 点积={dot_sc[top_cos_idx]:.4f}")

    # 归一化后余弦=点积等价验证
    q_norm = q_emb / (np.linalg.norm(q_emb) + 1e-12)
    d_norm = doc_embs / (np.linalg.norm(doc_embs, axis=1, keepdims=True) + 1e-12)
    equiv_diff = np.abs(cosine_similarity(q_emb, doc_embs) - (d_norm @ q_norm)).max()
    print(f"\n归一化条件下 余弦 vs (归一化点积) 最大差值 = {equiv_diff:.2e}（应≈0，单调等价）")

    # ============================================================
    # (d) 暴力k-NN  vs  简化图ANN（类HNSW思想）
    # ============================================================
    print("\n" + "=" * 60)
    print("【(d) 向量检索：暴力k-NN vs 简化图ANN(近似HNSW) 召回率/速度对比】")
    print("=" * 60)
    # 构造更大数据集用于ANN对比
    big_docs = [f"文档{i}：关于" + random.choice(
        ["深度学习", "自然语言处理", "计算机视觉", "强化学习", "大模型优化",
         "知识库检索", "推理加速", "模型压缩"]) + f"的主题描述{i}" for i in range(500)]
    big_docs[:len(all_chunks)] = all_chunks  # 混入真实chunk
    big_embs = embedder(big_docs)
    print(f"构造近邻库: {big_embs.shape[0]} 向量, 维{big_embs.shape[1]}")

    np.random.seed(42)
    ann = SimpleGraphANN(big_embs, M=8)

    queries_for_ann = [
        "Transformer自注意力机制原理",
        "GPT模型的参数规模",
        "BM25稀疏检索算法",
        "RoPE旋转位置编码",
        "FlashAttention显存优化",
    ]
    recalls_ann, times_brute, times_ann = [], [], []
    for q in queries_for_ann:
        qe = embedder(q)
        t0 = time.time()
        gt_idx, _ = brute_knn(qe, big_embs, k=5, metric="cosine")
        times_brute.append(time.time() - t0)
        t0 = time.time()
        ann_idx, _ = ann.search(qe, k=5, ef=40, max_steps=50)
        times_ann.append(time.time() - t0)
        hit = len(set(gt_idx) & set(ann_idx))
        recalls_ann.append(hit / 5)

    print(f"\n暴力kNN 平均耗时: {np.mean(times_brute)*1000:.2f} ms")
    print(f"图ANN   平均耗时: {np.mean(times_ann)*1000:.2f} ms")
    print(f"图ANN   平均召回率@5: {np.mean(recalls_ann):.2%} (Top-5命中比例)")
    print("[结论] 图ANN以可接受的召回损失换速度，规模越大优势越明显。")

    # ============================================================
    # (e) BM25 稀疏检索
    # ============================================================
    print("\n" + "=" * 60)
    print("【(e) BM25 稀疏检索实现 (TF-IDF + 词频饱和 + 长度归一化)】")
    print("=" * 60)
    docs_tokens = [simple_tokenize(d) for d in all_chunks]
    bm25 = BM25(docs_tokens, k1=1.5, b=0.75)

    q_bm25 = "RAG检索增强生成 三阶段"
    q_tokens = simple_tokenize(q_bm25)
    bm_results = bm25.search(q_tokens, topk=3)
    print(f"查询：{q_bm25}")
    print(f"分词：{q_tokens}")
    print(f"BM25 Top-3：")
    for i, (didx, score) in enumerate(bm_results):
        print(f"  #{i+1} (得分{score:.3f}): {all_chunks[didx][:50]}...")

    # 展示一个IDF例子
    kw = "transformer"
    print(f"\nIDF示例：词「{kw}」IDF = {bm25.idf(kw):.3f}")
    print(f"  (含该词文档数 df={bm25.df.get(kw,0)}, 总文档N={bm25.N})")

    # ============================================================
    # (f) 混合检索 + RRF 融合
    # ============================================================
    print("\n" + "=" * 60)
    print("【(f) 混合检索：稠密 + BM25 → RRF 融合】")
    print("=" * 60)
    q_mix = "GPT-4 模型 多模态 大参数"
    qm_tokens = simple_tokenize(q_mix)
    qm_emb = embedder(q_mix)
    dense_rank, _ = brute_knn(qm_emb, doc_embs, k=10, metric="cosine")
    bm_rank = [i for i, _ in bm25.search(qm_tokens, topk=10)]

    fused_rank = reciprocal_rank_fusion([dense_rank, bm_rank], k=60, topk=5)
    print(f"查询：{q_mix}")
    print(f"  稠密Top-5:    {dense_rank[:5]}")
    print(f"  BM25 Top-5:   {bm_rank[:5]}")
    print(f"  RRF融合Top-5: {fused_rank}")
    print(f"  融合结果：")
    for k, didx in enumerate(fused_rank):
        print(f"    #{k+1} [{didx:3d}]: {all_chunks[didx][:40]}...")

    # ============================================================
    # (g) Cross-Encoder 重排序
    # ============================================================
    print("\n" + "=" * 60)
    print("【(g) Cross-Encoder 重排序：两阶段检索架构演示】")
    print("=" * 60)
    torch.manual_seed(3)
    cross = ToyCrossEncoder(vocab_size=128, hidden=96)
    cross.eval()

    q_rerank = "BM25和稠密混合检索的工业方案"
    # 第一阶段：混合检索取Top-8
    qe_rr = embedder(q_rerank)
    dr, _ = brute_knn(qe_rr, doc_embs, k=8, metric="cosine")
    br = [i for i, _ in bm25.search(simple_tokenize(q_rerank), topk=8)]
    cand_ids = list(set(dr + br))
    cand_docs = [all_chunks[i] for i in cand_ids]
    print(f"查询：{q_rerank}")
    print(f"双塔召回候选数：{len(cand_docs)}")

    rerank_order, rerank_scores = cross.rerank(q_rerank, cand_docs, topk=5)
    print("Cross-Encoder重排结果：")
    for rank_k, (orig_pos, sc) in enumerate(zip(rerank_order, rerank_scores)):
        real_id = cand_ids[orig_pos]
        print(f"  #{rank_k+1}(得分{sc:.3f}, doc#{real_id}): {cand_docs[orig_pos][:45]}...")

    # ============================================================
    # (h) HyDE：假设答案嵌入检索
    # ============================================================
    print("\n" + "=" * 60)
    print("【(h) HyDE：假设答案(Hypothetical Document)嵌入检索】")
    print("=" * 60)
    q_hyde = "RoPE旋转位置编码的相对位置性质"
    hypo = mock_llm_hypo_answer(q_hyde)
    print(f"原查询：{q_hyde}")
    print(f"LLM生成假设答案：{hypo[:80]}...")

    qh_emb = embedder(q_hyde)
    hyp_emb = embedder(hypo)

    qh_rank, qh_scores = brute_knn(qh_emb, doc_embs, k=3, metric="cosine")
    hyp_rank, hyp_scores = brute_knn(hyp_emb, doc_embs, k=3, metric="cosine")

    def find_ground_truth(docs, keyword="旋转位置编码"):
        """找出包含关键词的ground truth doc idx"""
        return [i for i, d in enumerate(docs) if keyword in d]

    gt = find_ground_truth(all_chunks, "旋转位置编码")
    print(f"\nGround Truth (含「旋转位置编码」): {gt}")
    print(f"直接Q检索Top-3:     {qh_rank}, 命中GT数={len(set(qh_rank)&set(gt))}")
    print(f"Hypo答案检索Top-3:  {hyp_rank}, 命中GT数={len(set(hyp_rank)&set(gt))}")
    print("[结论] HyDE通过假设答案拉近query与doc分布空间，提升召回多样性。")

    # ============================================================
    # (i) Self-RAG：自主判断检索/相关性/忠实度
    # ============================================================
    print("\n" + "=" * 60)
    print("【(i) Self-RAG 规则版：检索触发 + 相关性过滤 + 忠实度约束】")
    print("=" * 60)
    self_rag = RuleBasedSelfRAG()

    test_queries = [
        "GPT-4有多少参数？",    # 触发检索
        "你好呀",               # 不触发
        "RAG的三阶段是什么？",  # 触发检索
    ]
    for qq in test_queries:
        ret = self_rag.should_retrieve(qq)
        ans = self_rag.self_rag_generate(qq, embedder, doc_embs, all_chunks, mock_llm_generate)
        print(f"\nQ: {qq}")
        print(f"  [Retrieve?] {'是' if ret else '否'}")
        print(f"  Answer: {ans[:100]}...")
        ctx = []
        if ret:
            idx, _ = brute_knn(embedder(qq), doc_embs, k=3)
            ctx = [all_chunks[i] for i in idx if self_rag.is_relevant(qq, all_chunks[i])]
        if ctx:
            print(f"  Faithfulness: {self_rag.faithfulness(ans, ctx):.2%}")

    # ============================================================
    # (j) Ragas 评估：Context Precision + Faithfulness 等
    # ============================================================
    print("\n" + "=" * 60)
    print("【(j) Ragas 评估指标：合成QA上计算 Context Precision / Faithfulness 等】")
    print("=" * 60)
    ragas = RagasLite(embedder)

    synthetic_qa = [
        {
            "query": "Transformer架构由谁提出？核心是什么？",
            "ground_truth": "Transformer架构由Vaswani等人于2017年提出，核心是自注意力机制。",
            "contexts": [],  # 将检索得到
        },
        {
            "query": "RAG系统分为哪三个阶段？",
            "ground_truth": "RAG分为索引、检索、生成三阶段，通过外部文档增强生成能力，减少幻觉。",
            "contexts": [],
        },
        {
            "query": "FlashAttention如何优化显存？",
            "ground_truth": "FlashAttention通过分块计算，显存从O(n²)降至O(n)，避免实例化完整注意力矩阵。",
            "contexts": [],
        },
    ]

    # 为每个QA检索contexts（取Top-4）
    for item in synthetic_qa:
        qe = embedder(item["query"])
        idx, _ = brute_knn(qe, doc_embs, k=4, metric="cosine")
        item["contexts"] = [all_chunks[i] for i in idx]
        item["answer"] = mock_llm_generate(item["query"], item["contexts"])

    print("合成QA评估结果：")
    print(f"{'Query':<14} {'CP':>5} {'Faith':>6} {'CR':>5} {'AR':>5}")
    cp_all, f_all, cr_all, ar_all = [], [], [], []
    for k, item in enumerate(synthetic_qa):
        cp = ragas.context_precision(item["query"], item["contexts"])
        f = ragas.faithfulness(item["answer"], item["contexts"])
        cr = ragas.context_recall(item["ground_truth"], item["contexts"])
        ar = ragas.answer_relevancy(item["query"], item["answer"])
        cp_all.append(cp); f_all.append(f); cr_all.append(cr); ar_all.append(ar)
        q_label = f"Q{k+1}"
        print(f"{q_label:<14} {cp:>5.2f} {f:>6.2%} {cr:>5.2%} {ar:>5.2f}")
    print(f"{'平均':<14} {np.mean(cp_all):>5.2f} {np.mean(f_all):>6.2%} {np.mean(cr_all):>5.2%} {np.mean(ar_all):>5.2f}")
    print("指标说明：")
    print("  CP=Context Precision (越高=越相关文档排名越前)")
    print("  Faith=Faithfulness    (越高=答案陈述越被context支持)")
    print("  CR=Context Recall     (越高=ground truth越被context覆盖)")
    print("  AR=Answer Relevancy   (越高=答案与query语义越相关)")

    print("\n" + "#" * 60)
    print("#  全部演示完成 ✅")
    print("#" * 60)
