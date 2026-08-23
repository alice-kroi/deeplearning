import torch
import torch.nn.functional as F
from typing import Dict, Callable, List
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tools import create_small_llm


class ToolDefinition:
    def __init__(self, name: str, description: str, fn: Callable):
        self.name = name
        self.description = description
        self.fn = fn

    def __call__(self, *args, **kwargs):
        return self.fn(*args, **kwargs)


def calculator(expression: str) -> str:
    try:
        return str(eval(expression))
    except Exception as e:
        return f"错误: {e}"


def weather(city: str) -> str:
    return f"{city} 晴天，温度 25°C"


def search(query: str) -> str:
    return f"搜索 '{query}' 的结果: ..."


def get_default_tools() -> Dict[str, ToolDefinition]:
    return {
        "Calculator": ToolDefinition("Calculator", "计算数学表达式", calculator),
        "Weather": ToolDefinition("Weather", "查询天气", weather),
        "Search": ToolDefinition("Search", "搜索信息", search),
    }


def run_tools_demo():
    print("=" * 60)
    print("工具定义演示")
    print("=" * 60)
    tools = get_default_tools()
    for name, tool in tools.items():
        print(f"  {name}: {tool.description}")
    print(f"\nCalculator('2+3*4'): {tools['Calculator']('2+3*4')}")
    print(f"Weather('北京'): {tools['Weather']('北京')}")
    print("\n工具: Agent 可调用的外部函数")


if __name__ == "__main__":
    run_tools_demo()