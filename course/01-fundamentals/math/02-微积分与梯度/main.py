import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from derivatives import test_derivatives
from gradient_desc import test_gradient_descent
from chain_rule import chain_rule_demo
from visualization import show_all


def main():
    print("=" * 60)
    print("微积分与梯度 - 课程代码演示")
    print("=" * 60)

    test_derivatives()
    print()
    test_gradient_descent()
    print()
    chain_rule_demo()
    print()

    try:
        show_all()
    except Exception as e:
        print(f"可视化生成失败: {e}")

    print("\n" + "=" * 60)
    print("课程要点总结:")
    print("=" * 60)
    print("1. 梯度是各偏导组成的向量, 指向函数上升最快方向")
    print("2. 链式法则是反向传播的数学根基")
    print("3. 梯度下降更新规则: w ← w - η·∇L")
    print("4. 雅可比是向量值函数的一阶导, 海森是二阶导")
    print("5. 数值差分是验证解析梯度的金标准")


if __name__ == "__main__":
    main()