import torch
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vector_store import SimpleVectorStore, TinyEmbedder
from rag_demo import rag_answer, react_agent_demo


def main():
    print("=" * 60)
    print("  RAG 与 Agent — 完整演示")
    print("=" * 60)

    print("\n【1】RAG 流程演示")
    print("=" * 60)
    embedder = TinyEmbedder(32, 16)
    store = SimpleVectorStore()
    store.set_embedder(embedder)
    store.add_documents([
        "GPT-4于2023年3月发布",
        "BERT于2018年由Google发布",
        "GPT-3于2020年发布，具备少样本学习能力",
        "Transformer架构于2017年提出",
    ])
    queries = [
        "GPT-4是哪一年发布的？",
        "BERT是谁开发的？",
    ]
    for q in queries:
        answer = rag_answer(q, store, embedder)
        print(f"\n  问题: {q}")
        print(f"  回答: {answer}")

    print("\n" + "=" * 60)
    print("【2】ReAct Agent 演示")
    print("=" * 60)
    react_agent_demo()

    print("\n" + "=" * 60)
    print("  所有演示完成！")
    print("=" * 60)


if __name__ == "__main__":
    main()