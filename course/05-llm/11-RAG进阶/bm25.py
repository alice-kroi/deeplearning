import math
from typing import List, Dict


def bm25_search(query: List[str], docs: List[List[str]], k1: float = 1.5,
                b: float = 0.75, top_k: int = 5) -> List[Dict]:
    avg_dl = sum(len(d) for d in docs) / len(docs)
    doc_freq = {}
    for doc in docs:
        for term in set(doc):
            doc_freq[term] = doc_freq.get(term, 0) + 1
    scores = []
    for i, doc in enumerate(docs):
        score = 0.0
        dl = len(doc)
        tf = {}
        for term in doc:
            tf[term] = tf.get(term, 0) + 1
        for term in query:
            if term in doc_freq:
                idf = math.log((len(docs) - doc_freq[term] + 0.5) / (doc_freq[term] + 0.5) + 1)
                tf_val = tf.get(term, 0)
                numerator = tf_val * (k1 + 1)
                denominator = tf_val + k1 * (1 - b + b * dl / avg_dl)
                score += idf * numerator / denominator
        scores.append({"doc_id": i, "score": score})
    scores.sort(key=lambda x: x["score"], reverse=True)
    return scores[:top_k]


def run_bm25():
    print("=" * 60)
    print("BM25 稀疏检索演示")
    print("=" * 60)
    docs = [["深度学习", "模型", "训练"], ["机器学习", "算法"], ["神经网络", "优化"], ["自然语言", "处理"]]
    query = ["深度学习", "模型"]
    results = bm25_search(query, docs, top_k=3)
    for r in results:
        print(f"  Doc {r['doc_id']}: score={r['score']:.4f}")
    print("\nBM25: 基于词频的稀疏检索算法")


if __name__ == "__main__":
    run_bm25()