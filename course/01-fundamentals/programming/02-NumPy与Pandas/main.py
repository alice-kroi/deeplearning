import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from numpy_ops import test_numpy_ops
from broadcasting import test_broadcasting
from pandas_demo import test_pandas
from visualization import show_all


def main():
    print("=" * 60)
    print("NumPy 与 Pandas - 课程代码演示")
    print("=" * 60)

    test_numpy_ops()
    print()
    test_broadcasting()
    print()
    test_pandas()
    print()

    try:
        show_all()
    except Exception as e:
        print(f"可视化生成失败: {e}")

    print("\n" + "=" * 60)
    print("课程要点总结:")
    print("=" * 60)
    print("1. NumPy ndarray 是同质多维数组, ML/DL 框架底层数据结构")
    print("2. 向量化用 ufunc 替代 Python 循环, 提速几十倍")
    print("3. 广播规则: 右对齐、1 可扩展、缺失当 1")
    print("4. axis=k 表示沿第 k 轴压缩, 结果去掉该维")
    print("5. Pandas DataFrame: loc/iloc、groupby、merge、pivot_table")
    print("6. 缺失值处理: isna/fillna/dropna")


if __name__ == "__main__":
    main()