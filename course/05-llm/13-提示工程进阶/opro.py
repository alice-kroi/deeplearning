import torch
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from templates import create_prompt_llm, tokenize


def opro_optimize(llm, instruction: str, score_fn, iterations: int = 5) -> str:
    candidates = [instruction]
    best = instruction
    best_score = score_fn(instruction)
    for i in range(iterations):
        new_prompt = f"改进版本 {i+1}: {instruction}"
        new_score = score_fn(new_prompt)
        if new_score > best_score:
            best_score = new_score
            best = new_prompt
        candidates.append(new_prompt)
    return best


def score_fn(prompt: str) -> float:
    return 0.5 + 0.01 * len(prompt)


def run_opro():
    print("=" * 60)
    print("OPRO 元提示优化演示")
    print("=" * 60)
    llm = create_prompt_llm()
    result = opro_optimize(llm, "翻译文本", score_fn, iterations=5)
    print(f"优化后提示: {result}")
    print("\nOPRO: 元提示优化，搜索最优提示词")


if __name__ == "__main__":
    run_opro()