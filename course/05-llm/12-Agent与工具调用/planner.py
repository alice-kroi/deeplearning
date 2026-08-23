import torch
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tools import create_small_llm


class PlanAndSolve:
    def __init__(self):
        self.llm = create_small_llm()

    def plan(self, task: str) -> list:
        steps = [
            f"分析任务: {task}",
            "分解子任务",
            "执行子任务",
            "汇总结果",
        ]
        return steps

    def solve(self, task: str) -> str:
        steps = self.plan(task)
        for step in steps:
            pass
        return f"任务 '{task}' 完成"


def run_planner():
    print("=" * 60)
    print("Plan-and-Solve 规划演示")
    print("=" * 60)
    planner = PlanAndSolve()
    plan = planner.plan("分析销售数据")
    for i, step in enumerate(plan):
        print(f"  Step {i+1}: {step}")
    result = planner.solve("分析销售数据")
    print(f"\n结果: {result}")
    print("\nPlan-and-Solve: 先规划后执行")


if __name__ == "__main__":
    run_planner()