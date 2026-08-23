import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from jailbreak import run_jailbreak
from gcg_attack import run_gcg
from defense import run_defense
from kgm_watermark import run_watermark
from bias_eval import run_bias_eval
from constitutional_ai import run_cai
from dp_sgd import run_dp_sgd


def main():
    print("=" * 60)
    print("课程：安全与对齐安全 —— 代码演示")
    print("=" * 60)
    run_jailbreak()
    run_gcg()
    run_defense()
    run_watermark()
    run_bias_eval()
    run_cai()
    run_dp_sgd()
    print("\n总结: 综合安全技术保护 LLM 系统")


if __name__ == "__main__":
    main()