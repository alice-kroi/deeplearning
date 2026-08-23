import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tools import run_llm_demo
from function_calling import run_tools_demo
from react_agent import run_react_agent
from planner import run_planner
from tree_of_thoughts import run_tot
from reflexion import run_reflexion
from memory import run_memory
from multi_agent import run_multi_agent


def main():
    print("=" * 60)
    print("课程：Agent 与工具调用 —— 代码演示")
    print("=" * 60)
    run_llm_demo()
    run_tools_demo()
    run_react_agent()
    run_planner()
    run_tot()
    run_reflexion()
    run_memory()
    run_multi_agent()
    print("\n总结: Agent 结合 LLM 和工具完成复杂任务")


if __name__ == "__main__":
    main()