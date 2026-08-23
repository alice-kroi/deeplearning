import torch
from typing import List
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tools import create_small_llm


class MultiAgentSystem:
    def __init__(self):
        self.llm = create_small_llm()
        self.agents = {
            "研究员": "负责搜集信息",
            "分析师": "负责分析数据",
            "撰写者": "负责撰写报告",
        }

    def collaborate(self, task: str) -> str:
        results = {}
        for name, role in self.agents.items():
            results[name] = f"{name}({role}): 处理 '{task}'"
        return f"多 Agent 协作完成 '{task}'"


def run_multi_agent():
    print("=" * 60)
    print("多 Agent 协作演示")
    print("=" * 60)
    system = MultiAgentSystem()
    result = system.collaborate("市场分析报告")
    print(f"协作结果: {result}")
    for name, role in system.agents.items():
        print(f"  {name}: {role}")
    print("\n多 Agent: 多个 Agent 协作完成复杂任务")


if __name__ == "__main__":
    run_multi_agent()