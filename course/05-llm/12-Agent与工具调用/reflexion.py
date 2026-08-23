import torch
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tools import create_small_llm


class ReflexionAgent:
    def __init__(self, max_trials: int = 3):
        self.llm = create_small_llm()
        self.max_trials = max_trials
        self.memory = []

    def reflect(self, trial: str, success: bool) -> str:
        if success:
            return f"反思: 尝试 '{trial}' 成功"
        else:
            return f"反思: 尝试 '{trial}' 失败，需要换一种方法"

    def solve(self, task: str) -> str:
        for trial in range(1, self.max_trials + 1):
            attempt = f"尝试 {trial}"
            success = (trial >= self.max_trials)
            reflection = self.reflect(attempt, success)
            self.memory.append({"trial": attempt, "reflection": reflection})
            if success:
                return f"任务 '{task}' 在第 {trial} 次尝试成功"
        return f"任务 '{task}' 失败"


def run_reflexion():
    print("=" * 60)
    print("Reflexion 自反思演示")
    print("=" * 60)
    agent = ReflexionAgent(max_trials=3)
    result = agent.solve("编写排序算法")
    print(f"结果: {result}")
    for m in agent.memory:
        print(f"  {m['reflection']}")
    print("\nReflexion: 自我反思，从失败中学习")


if __name__ == "__main__":
    run_reflexion()