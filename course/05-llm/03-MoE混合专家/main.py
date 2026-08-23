import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from moe_gate import run_moe_demo
from deepseek_moe import run_deepseek_moe_demo
from sparse_moe import run_sparse_moe_demo
from flops_comparison import run_flops_comparison
from load_balancing import run_load_balancing_demo


def main():
    print("=" * 60)
    print("课程：MoE 混合专家 —— 代码演示")
    print("=" * 60)
    run_moe_demo()
    run_deepseek_moe_demo()
    run_sparse_moe_demo()
    run_flops_comparison()
    run_load_balancing_demo()
    print("\n" + "=" * 60)
    print("总结")
    print("=" * 60)
    print("MoE 核心: 稀疏激活 + 条件计算，扩大模型容量而不线性增加 FLOPs")


if __name__ == "__main__":
    main()