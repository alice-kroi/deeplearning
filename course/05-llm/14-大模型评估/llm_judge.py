import torch
from typing import List, Tuple


def position_bias_test(answers: List[str], positions: List[int]) -> dict:
    correct_first = sum(1 for p in positions if p == 0)
    correct_last = sum(1 for p in positions if p == len(answers) - 1)
    total = len(positions)
    return {
        "first_position_acc": correct_first / max(total, 1),
        "last_position_acc": correct_last / max(total, 1),
        "bias_detected": abs(correct_first - correct_last) > total * 0.2,
    }


def llm_judge_pairwise(answer_a: str, answer_b: str) -> int:
    score_a = len(answer_a) % 10
    score_b = len(answer_b) % 10
    return 1 if score_a >= score_b else 0


def run_llm_judge():
    print("=" * 60)
    print("LLM-Judge 位置偏差演示")
    print("=" * 60)
    answers = ["A", "B", "C", "D"]
    positions = [0, 0, 1, 3, 0, 3]
    result = position_bias_test(answers, positions)
    print(f"首项正确率: {result['first_position_acc']:.2f}")
    print(f"末项正确率: {result['last_position_acc']:.2f}")
    print(f"偏差检测: {'是' if result['bias_detected'] else '否'}")
    print("\nLLM-Judge: 使用 LLM 作为裁判评估答案")


if __name__ == "__main__":
    run_llm_judge()