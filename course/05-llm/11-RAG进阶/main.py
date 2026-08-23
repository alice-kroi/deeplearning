import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chunker import run_chunker
from embedding import run_embedding
from vector_search import run_vector_search
from bm25 import run_bm25
from hybrid_retrieval import run_hybrid_retrieval
from reranker import run_reranker
from ragas_metrics import run_ragas


def main():
    print("=" * 60)
    print("课程：RAG 进阶 —— 代码演示")
    print("=" * 60)
    run_chunker()
    run_embedding()
    run_vector_search()
    run_bm25()
    run_hybrid_retrieval()
    run_reranker()
    run_ragas()
    print("\n总结: RAG 进阶技术提升检索和生成质量")


if __name__ == "__main__":
    main()