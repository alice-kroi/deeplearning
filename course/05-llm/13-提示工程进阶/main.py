import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from templates import run_llm_demo
from cot import run_cot
from self_consistency import run_sc
from tree_of_thoughts import run_tot
from least_to_most import run_ltm
from ape import run_ape
from opro import run_opro
from injection_defense import run_defense


def main():
    print("=" * 60)
    print("课程：提示工程进阶 —— 代码演示")
    print("=" * 60)
    run_llm_demo()
    run_cot()
    run_sc()
    run_tot()
    run_ltm()
    run_ape()
    run_opro()
    run_defense()
    print("\n总结: 提示工程提升 LLM 的推理能力")


if __name__ == "__main__":
    main()