import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from logprob import run_logprob_demo
from dpo_loss import run_dpo_loss_demo
from simpo import run_simpo_demo
from kto import run_kto_demo
from ipo import run_ipo_demo
from orpo import run_orpo_demo
from comparison import run_comparison


def main():
    print("=" * 60)
    print("课程：DPO 与直接对齐 —— 代码演示")
    print("=" * 60)
    run_logprob_demo()
    run_dpo_loss_demo()
    run_simpo_demo()
    run_kto_demo()
    run_ipo_demo()
    run_orpo_demo()
    run_comparison()
    print("\n" + "=" * 60)
    print("总结: 直接对齐方法无需奖励模型，简化 RLHF 流程")


if __name__ == "__main__":
    main()