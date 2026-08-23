import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from vector_ops import test_vector_ops
from matrix_ops import test_matrix_ops
from eigendecomp import test_eigen
from visualization import show_all


def main():
    print("=" * 60)
    print("线性代数基础 - 课程代码演示")
    print("=" * 60)

    test_vector_ops()
    print()
    test_matrix_ops()
    print()
    test_eigen()
    print()

    try:
        show_all()
    except Exception as e:
        print(f"可视化生成失败: {e}")

    print("\n" + "=" * 60)
    print("课程要点总结:")
    print("=" * 60)
    print("1. 向量与矩阵是深度学习数据的载体")
    print("2. @ 是矩阵乘, * 是逐元素乘, 二者必须分清")
    print("3. 求解线性方程组优先用 solve/lstsq, 避免显式求逆")
    print("4. 特征分解揭示方阵的主轴方向, SVD 是其任意矩阵的推广")
    print("5. 低秩近似 (保留前 k 个奇异值) 是 PCA、压缩、去噪的基础")


if __name__ == "__main__":
    main()