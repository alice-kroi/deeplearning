import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from distributions import test_distributions
from bayes import medical_test_example, spam_filter_example
from mle import mle_optimization_demo
from information import test_information


def main():
    print("=" * 60)
    print("概率与统计 - 课程代码演示")
    print("=" * 60)

    test_distributions()
    print()
    medical_test_example()
    print()
    spam_filter_example()
    print()
    mle_optimization_demo()
    print()
    test_information()

    print("\n" + "=" * 60)
    print("课程要点总结:")
    print("=" * 60)
    print("1. 正态分布因中心极限定理无处不在")
    print("2. 贝叶斯公式 = 先验 + 似然 → 后验")
    print("3. MLE 在无先验时是参数估计的默认方法")
    print("4. 熵衡量不确定性, 交叉熵 = 熵 + KL")
    print("5. 最小化交叉熵 ⟺ 最小化 KL ⟺ 让 q 逼近 p")


if __name__ == "__main__":
    main()