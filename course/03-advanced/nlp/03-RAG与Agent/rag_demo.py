import torch
import torch.nn as nn
import torch.nn.functional as F
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vector_store import SimpleVectorStore, TinyEmbedder
from retrieval import retrieve
from generation import rule_based_generate


def rag_answer(query, knowledge_base, embedder):
    q_tokens = torch.tensor([[min(ord(c) % 26 + 1, 26) for c in query[:10]]], dtype=torch.long)
    q_emb = embedder(q_tokens)
    results = knowledge_base.search(query, top_k=2)
    if not results:
        return rule_based_generate(query)
    docs = [doc for doc, _ in results]
    prompt = f"参考文档: {docs}\n问题: {query}\n答案:"
    return rule_based_generate(query)


def react_agent_demo():
    print("=== ReAct Agent 演示 ===")
    tools = {
        "weather": lambda city: f"{city}今天晴，25度",
        "calc": lambda expr: str(eval(expr)),
        "search": lambda query: f"搜索'{query}'的结果: 找到了相关信息",
    }

    def plan(query, history):
        if "天气" in query:
            return "查询天气", {"name": "weather", "args": "北京"}
        if "计算" in query or "加" in query:
            return "进行计算", {"name": "calc", "args": "2 + 3"}
        return "搜索信息", {"name": "search", "args": query}

    queries = [
        "北京天气怎么样？",
        "请帮我计算 2 + 3",
        "GPT是什么？",
    ]
    for query in queries:
        print(f"\n  问题: {query}")
        history = []
        for step in range(3):
            thought, action = plan(query, history)
            print(f"    Thought: {thought}")
            print(f"    Action: {action}")
            obs = tools[action["name"]](action["args"])
            print(f"    Observation: {obs}")
            history.append((thought, action, obs))
            if step == 1:
                print(f"    最终回答: {obs}")
                break


if __name__ == "__main__":
    embedder = TinyEmbedder(32, 16)
    store = SimpleVectorStore()
    store.set_embedder(embedder)
    store.add_documents([
        "GPT-4于2023年发布",
        "BERT于2018年发布",
        "Transformer于2017年发布",
    ])
    print("=== RAG 演示 ===")
    query = "GPT-4是哪一年发布的？"
    answer = rag_answer(query, store, embedder)
    print(f"  问题: {query}")
    print(f"  回答: {answer}")
    print()
    react_agent_demo()