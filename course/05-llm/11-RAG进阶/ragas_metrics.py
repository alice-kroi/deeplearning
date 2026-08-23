import torch
from typing import List


def faithfulness_score(claims: List[str], contexts: List[str]) -> float:
    if not claims:
        return 0.0
    faithful = sum(1 for c in claims if any(c[:4] in ctx for ctx in contexts))
    return faithful / len(claims)


def answer_relevance(question: str, answer: str) -> float:
    q_words = set(question)
    a_words = set(answer)
    overlap = q_words & a_words
    return len(overlap) / max(len(q_words), 1)


def context_precision(relevant: List[str], retrieved: List[str]) -> float:
    if not retrieved:
        return 0.0
    hits = sum(1 for r in retrieved if r in relevant)
    return hits / len(retrieved)


def run_ragas():
    print("=" * 60)
    print("Ragas 评估指标演示")
    print("=" * 60)
    q = "什么是深度学习?"
    a = "深度学习是机器学习的一种方法"
    contexts = ["深度学习是机器学习的分支", "神经网络训练"]
    claims = ["深度学习是机器学习的一种方法"]
    print(f"忠实度: {faithfulness_score(claims, contexts):.2f}")
    print(f"答案相关性: {answer_relevance(q, a):.2f}")
    print(f"上下文精度: {context_precision(['深度学习'], ['深度学习', '神经网络']):.2f}")
    print("\nRagas: RAG 系统评估框架")


if __name__ == "__main__":
    run_ragas()