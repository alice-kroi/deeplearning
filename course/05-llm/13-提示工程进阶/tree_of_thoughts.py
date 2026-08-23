import torch
from typing import List
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from templates import create_prompt_llm, tokenize


def tree_of_thoughts(llm, question: str, num_branches: int = 3, depth: int = 3) -> List[str]:
    current_level = [question]
    paths = []
    for d in range(depth):
        next_level = []
        for node in current_level:
            for b in range(num_branches):
                prompt = tokenize(node)
                result = llm.generate(prompt, max_new_tokens=3, temperature=0.9)
                next_level.append(f"分支{b+1}")
        current_level = next_level[:num_branches]
    return current_level


def run_tot():
    print("=" * 60)
    print("Tree-of-Thoughts 提示工程演示")
    print("=" * 60)
    llm = create_prompt_llm()
    paths = tree_of_thoughts(llm, "写一首诗", num_branches=2, depth=2)
    print(f"探索路径数: {len(paths)}")
    print("\nToT: 提示工程中的树形搜索")


if __name__ == "__main__":
    run_tot()