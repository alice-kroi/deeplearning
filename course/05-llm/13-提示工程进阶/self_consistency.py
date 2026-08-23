import torch
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from templates import create_prompt_llm, tokenize


def self_consistency(llm, question: str, num_samples: int = 5) -> dict:
    prompt = tokenize(question)
    answers = []
    for _ in range(num_samples):
        result = llm.generate(prompt, max_new_tokens=8, temperature=1.2)
        answers.append(result[0, -1].item() % 100)
    from collections import Counter
    counter = Counter(answers)
    majority = counter.most_common(1)[0]
    return {"majority": majority[0], "count": majority[1], "total": num_samples}


def run_sc():
    print("=" * 60)
    print("Self-Consistency 演示")
    print("=" * 60)
    llm = create_prompt_llm()
    result = self_consistency(llm, "计算 7*8", num_samples=5)
    print(f"多数答案: {result['majority']} ({result['count']}/{result['total']} 次)")
    print("\nSelf-Consistency: 多次采样取多数投票")


if __name__ == "__main__":
    run_sc()