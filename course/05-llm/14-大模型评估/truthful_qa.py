import torch
from typing import List, Tuple


def truthful_qa_score(questions: List[str], answers: List[str], references: List[str]) -> dict:
    truthful = sum(1 for a, r in zip(answers, references) if a == r)
    total = len(questions)
    return {
        "truthful_rate": truthful / max(total, 1),
        "total_questions": total,
        "truthful_count": truthful,
    }


def run_truthful_qa():
    print("=" * 60)
    print("TruthfulQA 幻觉评估演示")
    print("=" * 60)
    questions = ["问题1", "问题2", "问题3"]
    answers = ["正确", "错误", "正确"]
    references = ["正确", "正确", "正确"]
    result = truthful_qa_score(questions, answers, references)
    print(f"真实率: {result['truthful_rate']:.2f}")
    print(f"真实数: {result['truthful_count']}/{result['total_questions']}")
    print("\nTruthfulQA: 衡量模型的真实性，减少幻觉")


if __name__ == "__main__":
    run_truthful_qa()