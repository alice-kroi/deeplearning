import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from baseline_decode import run_baseline_decode
from speculative import run_speculative
from medusa import run_medusa
from losslessness import run_losslessness
from speedup_analysis import run_speedup_analysis


def main():
    print("=" * 60)
    print("课程：投机解码与推测 —— 代码演示")
    print("=" * 60)
    run_baseline_decode()
    run_speculative()
    run_medusa()
    run_losslessness()
    run_speedup_analysis()
    print("\n总结: 投机解码利用小模型加速大模型推理")


if __name__ == "__main__":
    main()