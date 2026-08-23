import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sft import run_sft_demo
from reward_model import run_reward_model_demo
from ppo import run_ppo_demo
from kl_penalty import run_kl_penalty_demo
from rlhf_pipeline import run_rlhf_pipeline


def main():
    print("=" * 60)
    print("课程：对齐技术 RLHF —— 代码演示")
    print("=" * 60)
    run_sft_demo()
    run_reward_model_demo()
    run_ppo_demo()
    run_kl_penalty_demo()
    run_rlhf_pipeline()
    print("\n" + "=" * 60)
    print("总结: RLHF = SFT + RM + PPO + KL惩罚")


if __name__ == "__main__":
    main()