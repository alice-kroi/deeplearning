import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mmlu_eval import run_mmlu
from pass_at_k import run_pass_at_k
from arena_elo import run_arena_elo
from llm_judge import run_llm_judge
from truthful_qa import run_truthful_qa
from needle_eval import run_needle_eval
from membership_inference import run_mia


def main():
    print("=" * 60)
    print("课程：大模型评估 —— 代码演示")
    print("=" * 60)
    run_mmlu()
    run_pass_at_k()
    run_arena_elo()
    run_llm_judge()
    run_truthful_qa()
    run_needle_eval()
    run_mia()
    print("\n总结: 多维度评估大模型能力")


if __name__ == "__main__":
    main()