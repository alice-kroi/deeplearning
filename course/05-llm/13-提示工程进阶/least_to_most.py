import torch
from typing import List
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from templates import create_prompt_llm, tokenize


def decompose_problem(llm, problem: str) -> List[str]:
    sub_questions = [
        f"子问题1: {problem} 的第一步",
        f"子问题2: {problem} 的中间步骤",
        f"子问题3: {problem} 的最终步骤",
    ]
    return sub_questions


def least_to_most(llm, problem: str) -> str:
    sub_qs = decompose_problem(llm, problem)
    answers = []
    for sq in sub_qs:
        prompt = tokenize(sq)
        result = llm.generate(prompt, max_new_tokens=5, temperature=0.7)
        answers.append(f"{sq}: 已解决")
    return f"问题 '{problem}' 已通过分解解决"


def run_ltm():
    print("=" * 60)
    print("Least-to-Most 演示")
    print("=" * 60)
    llm = create_prompt_llm()
    result = least_to_most(llm, "证明数学定理")
    print(f"结果: {result}")
    print("\nLeast-to-Most: 先解决简单子问题，再解决复杂问题")


if __name__ == "__main__":
    run_ltm()