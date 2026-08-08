"""RAG 与 Agent 演示：向量检索 + RAG 流程 + ReAct 风格 Agent。
运行：python 03-RAG与Agent.py
依赖：torch（CPU 即可，秒级运行）
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------- 1. 简化版 Embedder ----------
class TinyEmbedder(nn.Module):
    """把 token id 序列编码为定长向量（平均池化 + 投影）。"""

    def __init__(self, vocab_size, embed_dim):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, embed_dim)
        self.proj = nn.Linear(embed_dim, embed_dim)

    def forward(self, token_ids):
        # token_ids: (B, L) -> (B, D)
        x = self.emb(token_ids).mean(dim=1)
        return self.proj(x)


# ---------- 2. 简化分词（字符级 + 词级混合） ----------
class SimpleTokenizer:
    def __init__(self):
        self.vocab = {}
        self.id2word = {}

    def fit(self, texts):
        words = set()
        for t in texts:
            words.update(t.split())
        for w in sorted(words):
            self.vocab[w] = len(self.vocab)
            self.id2word[len(self.id2word)] = w
        return self

    def encode(self, text):
        return [self.vocab.get(w, 0) for w in text.split()]


# ---------- 3. 向量检索 ----------
def retrieve(query_emb, doc_embs, topk=2):
    """query_emb: (D,)  doc_embs: (N, D)"""
    sims = F.cosine_similarity(query_emb.unsqueeze(0), doc_embs)
    vals, idx = sims.topk(min(topk, len(sims)))
    return idx.tolist(), vals.tolist()


# ---------- 4. RAG 流程 ----------
def rag_answer(query_text, knowledge_base, embedder, tokenizer, topk=2):
    """完整 RAG: 编码查询 -> 检索 -> 拼 prompt -> 生成答案（规则生成器模拟 LLM）。"""
    # 1. 编码查询
    q_ids = torch.tensor([tokenizer.encode(query_text)])
    q_emb = embedder(q_ids)[0]

    # 2. 检索
    idx, sims = retrieve(q_emb, knowledge_base["embs"], topk=topk)
    retrieved_docs = [knowledge_base["docs"][i] for i in idx]

    # 3. 拼 prompt
    prompt = "参考文档:\n"
    for d in retrieved_docs:
        prompt += f"  - {d}\n"
    prompt += f"问题: {query_text}\n答案:"

    # 4. 模拟 LLM 生成（这里用规则：从检索文档中抽取包含关键词的句子）
    answer = mock_llm_generate(query_text, retrieved_docs)
    return answer, retrieved_docs, sims


def mock_llm_generate(query, docs):
    """模拟 LLM：从检索文档中找最相关的句子作为答案。"""
    query_words = set(query.split())
    best_sentence = None
    best_score = 0
    for d in docs:
        for sentence in d.split("。"):
            sent_words = set(sentence.split())
            overlap = len(query_words & sent_words)
            if overlap > best_score:
                best_score = overlap
                best_sentence = sentence.strip()
    if best_sentence is None:
        return "抱歉，未找到相关信息。"
    return best_sentence + "。"


# ---------- 5. ReAct Agent ----------
def react_agent(query, tools, max_steps=5):
    """基于规则的 ReAct Agent demo。
    tools: dict {name: callable}
    """
    print(f"\n  Agent 开始处理: {query}")
    history = []
    for step in range(max_steps):
        # 模拟 LLM 的"思考"：根据 query 与历史决定下一步
        thought, action = mock_agent_plan(query, history, tools)
        print(f"  [Step {step+1}] Thought: {thought}")
        print(f"            Action:  {action['name']}({action.get('args', '')})")

        if action["name"] == "finish":
            print(f"            最终答案: {action['answer']}")
            return action["answer"]

        # 执行工具
        if action["name"] in tools:
            obs = tools[action["name"]](action["args"])
            print(f"            Observation: {obs}")
            history.append((thought, action, obs))
        else:
            print(f"            Observation: 工具 {action['name']} 不存在")
            history.append((thought, action, "工具不存在"))
    print("  达到最大步数，停止")
    return None


def mock_agent_plan(query, history, tools):
    """模拟 LLM 的规划能力（基于规则）。"""
    # 如果还没查过天气且问题涉及天气
    if "天气" in query or "温度" in query:
        if not any(a["name"] == "weather" for _, a, _ in history):
            # 提取城市（简单匹配）
            city = "北京"
            for c in ["北京", "上海", "广州", "深圳"]:
                if c in query:
                    city = c
                    break
            return f"我需要查询{city}的天气", {"name": "weather", "args": city}
    if "计算" in query or "+" in query or "-" in query:
        if not any(a["name"] == "calculator" for _, a, _ in history):
            # 简单提取算式
            expr = "1+1"
            for token in query.split():
                if any(op in token for op in "+-*/"):
                    expr = token
                    break
            return f"我需要计算 {expr}", {"name": "calculator", "args": expr}
    # 否则结束
    if history:
        last_obs = history[-1][2]
        return "已获取信息，可以回答", {"name": "finish", "answer": f"根据查询: {last_obs}"}
    return "无需工具", {"name": "finish", "answer": "我无法回答这个问题"}


def main():
    torch.manual_seed(0)

    print("=" * 60)
    print("1. RAG 演示：向量检索 + 知识增强生成")
    # 知识库
    docs = [
        "GPT-4 是 OpenAI 于 2023 年 3 月 发布的 大语言 模型",
        "BERT 是 Google 于 2018 年 发布的 预训练 模型",
        "Transformer 是 2017 年 Google 提出的 架构",
        "GPT-3 于 2020 年 发布 参数量 1750 亿",
        "ViT 是 2020 年 提出 的 视觉 Transformer 模型",
    ]

    tokenizer = SimpleTokenizer().fit(docs)
    print(f"  词表大小: {len(tokenizer.vocab)}")

    embedder = TinyEmbedder(len(tokenizer.vocab) + 1, embed_dim=16)

    # 编码所有文档
    with torch.no_grad():
        doc_ids = [torch.tensor([tokenizer.encode(d)]) for d in docs]
        doc_embs = torch.cat([embedder(d) for d in doc_ids], dim=0)
    print(f"  文档向量库: {tuple(doc_embs.shape)}")

    # 简单训练 embedder：让相同文档的两次编码相近，不同文档相远
    opt = torch.optim.Adam(embedder.parameters(), lr=0.01)
    for epoch in range(50):
        # 对每个文档，构造正样本（自身）与负样本（其他文档）
        total_loss = 0
        for i, d in enumerate(doc_ids):
            q = embedder(d)  # (1, D)
            pos = embedder(docs_ids_for_doc(i, doc_ids))  # 自身
            neg_idx = (i + 1) % len(doc_ids)
            neg = embedder(doc_ids[neg_idx])
            loss = (
                -F.logsigmoid((q * pos).sum(-1)).mean()
                - F.logsigmoid(-(q * neg).sum(-1)).mean()
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
            total_loss += loss.item()
        if epoch % 10 == 0:
            print(f"  embedder epoch {epoch}  loss={total_loss/len(doc_ids):.4f}")

    # 重新编码文档
    with torch.no_grad():
        doc_embs = torch.cat([embedder(d) for d in doc_ids], dim=0)

    knowledge_base = {"docs": docs, "embs": doc_embs}

    # 测试 RAG
    queries = [
        "GPT-4 什么 时候 发布",
        "Transformer 什么 时候 提出",
        "GPT-3 参数量 多少",
    ]
    for q in queries:
        answer, retrieved, sims = rag_answer(
            q, knowledge_base, embedder, tokenizer, topk=2
        )
        print(f"\n  查询: {q}")
        print(f"  检索文档:")
        for i, (d, s) in enumerate(zip(retrieved, sims)):
            print(f"    [{i}] sim={s:.3f}  {d}")
        print(f"  答案: {answer}")

    print("\n" + "=" * 60)
    print("2. ReAct Agent 演示")

    # 定义工具
    def weather(city):
        mock_data = {"北京": "晴 25度", "上海": "多云 28度", "广州": "雨 30度"}
        return mock_data.get(city, "未知")

    def calculator(expr):
        try:
            return str(eval(expr))
        except Exception:
            return "计算错误"

    tools = {"weather": weather, "calculator": calculator}

    react_agent("北京 今天 天气 如何", tools)
    react_agent("计算 23+45", tools)

    print("\n" + "=" * 60)
    print("演示完成 ✓  RAG 检索增强与 ReAct Agent 均正常运行")


def docs_ids_for_doc(i, doc_ids):
    """返回第 i 个文档的 id（用于正样本）。"""
    return doc_ids[i]


if __name__ == "__main__":
    main()
