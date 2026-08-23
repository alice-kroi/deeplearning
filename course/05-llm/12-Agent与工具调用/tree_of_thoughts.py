import torch
from typing import List
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tools import create_small_llm


class TreeOfThoughts:
    def __init__(self, branching: int = 3, max_depth: int = 3):
        self.llm = create_small_llm()
        self.branching = branching
        self.max_depth = max_depth

    def generate_candidates(self, prompt: str) -> List[str]:
        candidates = []
        for _ in range(self.branching):
            seed = torch.randint(0, 200, (1, 5))
            out = self.llm.generate(seed, max_new_tokens=10, temperature=0.9)
            candidates.append(f"候选方案 {len(candidates)+1}")
        return candidates

    def evaluate(self, candidate: str) -> float:
        return 0.5 + 0.3 * (hash(candidate) % 100) / 100.0

    def search(self, task: str) -> str:
        current = [task]
        for depth in range(self.max_depth):
            next_level = []
            for node in current:
                candidates = self.generate_candidates(node)
                scored = [(c, self.evaluate(c)) for c in candidates]
                scored.sort(key=lambda x: x[1], reverse=True)
                next_level.extend([s[0] for s in scored[:2]])
            current = next_level[:self.branching]
        return current[0] if current else task


def run_tot():
    print("=" * 60)
    print("Tree-of-Thoughts 演示")
    print("=" * 60)
    tot = TreeOfThoughts(branching=2, max_depth=2)
    result = tot.search("解决数学问题")
    print(f"搜索结果: {result}")
    print("\nTree-of-Thoughts: 树形搜索探索多个推理路径")


if __name__ == "__main__":
    run_tot()