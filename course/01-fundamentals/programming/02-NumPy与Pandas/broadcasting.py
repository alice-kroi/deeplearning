import numpy as np


def test_broadcasting():
    print("=" * 50)
    print("NumPy 广播规则演示")
    print("=" * 50)

    print(f"\n广播规则:")
    print(f"  1. 从右往左对齐维度")
    print(f"  2. 某维度为 1 或缺失 → 沿该维度复制以匹配")
    print(f"  3. 否则形状必须相同")
    print(f"  口诀: 维度从右对齐, 1 可扩展, 缺失当 1")

    print(f"\n1. 标量与数组广播")
    a = np.array([1, 2, 3])
    print(f"   a = {a}")
    print(f"   a + 10 = {a + 10}")
    print(f"   a * 2 = {a * 2}")

    print(f"\n2. 行向量与矩阵广播")
    M = np.arange(12).reshape(3, 4)
    row = np.array([10, 20, 30, 40])
    print(f"   M (3,4) = \n{M}")
    print(f"   row (4,) = {row}")
    print(f"   M + row: (3,4) + (4,) → (4,) 视为 (1,4) → 广播为 (3,4)")
    print(f"   结果 = \n{M + row}")

    print(f"\n3. 列向量与矩阵广播")
    col = np.array([100, 200, 300]).reshape(3, 1)
    print(f"   col (3,1) = \n{col}")
    print(f"   M + col: (3,4) + (3,1) → (3,1) 广播为 (3,4)")
    print(f"   结果 = \n{M + col}")

    print(f"\n4. 行向量 vs 列向量的陷阱")
    v = np.array([1, 2, 3])
    v_col = v.reshape(-1, 1)
    print(f"   v (3,) = {v}, v_col (3,1) = \n{v_col}")
    print(f"   v + v: (3,) + (3,) = (3,) → 逐元素加 = {v + v}")
    print(f"   v + v_col: (3,) + (3,1) → 广播为 (3,3)!")
    print(f"   结果 = \n{v + v_col}")
    print(f"   注意: (3,) 与 (3,1) 相加会广播成 (3,3)!")

    print(f"\n5. 实际应用 - 特征标准化")
    features = np.array([[1.0, 2.0, 3.0],
                         [4.0, 5.0, 6.0],
                         [7.0, 8.0, 9.0]])
    mu = features.mean(axis=0)
    sigma = features.std(axis=0)
    print(f"   features = \n{features}")
    print(f"   mu = {mu}, sigma = {sigma}")
    normalized = (features - mu) / sigma
    print(f"   标准化后 = \n{normalized}")
    print(f"   验证: 均值 ≈ 0: {normalized.mean(axis=0)}")
    print(f"   验证: 标准差 ≈ 1: {normalized.std(axis=0)}")

    print(f"\n6. 加偏置 (深度学习中常见)")
    activations = np.random.RandomState(42).randn(2, 3)
    bias = np.array([0.1, -0.2, 0.3])
    print(f"   activations (2,3) = \n{activations}")
    print(f"   bias (3,) = {bias}")
    print(f"   activations + bias = \n{activations + bias}")

    print(f"\n7. 外积运算")
    a = np.array([1, 2, 3])
    b = np.array([10, 20])
    print(f"   a = {a}, b = {b}")
    print(f"   a[:,None] + b[None,:] = \n{a[:, None] + b[None, :]}")
    print(f"   这就是广播的本质: 先对齐再复制")


if __name__ == "__main__":
    test_broadcasting()