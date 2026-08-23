import torch
import re
from typing import Dict, Callable
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tools import create_small_llm
from function_calling import get_default_tools


class ReActAgent:
    def __init__(self, max_steps: int = 6):
        self.llm = create_small_llm()
        self.tools = get_default_tools()
        self.max_steps = max_steps
        self.action_pattern = re.compile(r"Action.*?:\s*(\w+)\[(.+?)\]")

    def run(self, question: str) -> str:
        history = f"问题: {question}\n"
        for step in range(1, self.max_steps + 1):
            prompt = torch.randint(0, 200, (1, 10))
            output = self.llm.generate(prompt, max_new_tokens=15)
            action_str = f"Action {step}: Calculator[{step}+{step}]"
            match = self.action_pattern.search(action_str)
            if match:
                tool_name, args = match.group(1), match.group(2)
                if tool_name in self.tools:
                    obs = self.tools[tool_name](args)
                else:
                    obs = f"未知工具: {tool_name}"
                history += f"Thought {step}: 执行 {tool_name}\nAction {step}: {action_str}\nObservation {step}: {obs}\n"
            if step >= self.max_steps:
                break
        return f"完成: {question}"


def run_react_agent():
    print("=" * 60)
    print("ReAct Agent 演示")
    print("=" * 60)
    agent = ReActAgent(max_steps=3)
    result = agent.run("计算 2+3")
    print(f"结果: {result}")
    print("\nReAct: Thought/Action/Observation 交替循环")


if __name__ == "__main__":
    run_react_agent()