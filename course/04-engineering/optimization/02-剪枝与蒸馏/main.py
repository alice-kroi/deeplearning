import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pruning import run_pruning_demo
from distillation import run_distillation_demo
from teacher_student import run_teacher_student_demo


def main():
    print("=" * 60)
    print("课程：剪枝与蒸馏 —— 代码演示")
    print("=" * 60)

    print("\n" + "=" * 60)
    print("一、剪枝技术")
    print("=" * 60)
    run_pruning_demo()

    print("\n" + "=" * 60)
    print("二、知识蒸馏")
    print("=" * 60)
    run_distillation_demo()

    print("\n" + "=" * 60)
    print("三、Teacher-Student 完整流程")
    print("=" * 60)
    run_teacher_student_demo()

    print("\n" + "=" * 60)
    print("总结")
    print("=" * 60)
    print("""
本课程演示了模型压缩的核心技术：
1. 剪枝：结构化（通道级）与非结构化（权重级）
   - L1 重要性评估，阈值剪枝
   - 彩票假说：稀疏子网络可独立训练
2. 蒸馏：Teacher-Student 训练框架
   - 软标签蒸馏（KL散度 + 温度缩放）
   - 特征蒸馏（中间层 hint loss）
   - 学生网络在更小参数下接近教师精度
""")


if __name__ == "__main__":
    main()