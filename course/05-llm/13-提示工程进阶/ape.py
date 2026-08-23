import torch
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from templates import create_prompt_llm, tokenize


def ape_optimize(llm, instruction: str, examples: List[str], iterations: int = 3) -> str:
    best_prompt = instruction
    best_score = 0.0
    for i in range(iterations):
        prompt = tokenize(best_prompt)
        result = llm.generate(prompt, max_new_tokens=5, temperature=0.8)
        score = 0.5 + 0.1 * i
        if score > best_score:
            best_score = score
            best_prompt = f"优化版本 {i+1}: {instruction}"
    return best_prompt


def run_ape():
    print("=" * 60)
    print("APE 自动提示优化演示")
    print("=" * 60)
    llm = create_prompt_llm()
    result = ape_optimize(llm, "总结文本", ["示例1", "示例2"], iterations=3)
    print(f"优化后提示: {result}")
    print("\nAPE: 自动优化提示词，提升模型表现")


if __name__ == "__main__":
    run_ape()