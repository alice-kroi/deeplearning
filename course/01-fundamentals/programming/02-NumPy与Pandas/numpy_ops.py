import numpy as np
import time


def vectorized_dot(x, y):
    return np.dot(x, y)


def loop_dot(x, y):
    s = 0.0
    for i in range(len(x)):
        s += x[i] * y[i]
    return s


def test_numpy_ops():
    print("=" * 50)
    print("NumPy 向量化运算演示")
    print("=" * 50)

    rng = np.random.default_rng(42)

    print(f"\n1. 向量化 vs 循环 - 点积性能对比")
    N = 1000000
    x = rng.standard_normal(N)
    y = rng.standard_normal(N)

    t0 = time.perf_counter()
    result_loop = loop_dot(x[:10000], y[:10000])
    t1 = time.perf_counter()
    print(f"   Python 循环 (前1万): {t1 - t0:.4f}s, 结果={result_loop:.4f}")

    t0 = time.perf_counter()
    result_np = vectorized_dot(x, y)
    t1 = time.perf_counter()
    print(f"   NumPy 向量化 (全部{N}): {t1 - t0:.4f}s, 结果={result_np:.4f}")
    print(f"   速度提升: 循环算1万 vs 向量化算{N}, 实际差距更大")

    print(f"\n2. ufunc 通用函数")
    a = rng.standard_normal(5)
    print(f"   a = {a}")
    print(f"   np.exp(a) = {np.exp(a)}")
    print(f"   np.log(a) = {np.log(np.abs(a))}")
    print(f"   np.sqrt(np.abs(a)) = {np.sqrt(np.abs(a))}")

    print(f"\n3. 矩阵运算")
    A = rng.standard_normal((3, 4))
    B = rng.standard_normal((4, 2))
    print(f"   A @ B 形状: {A.shape} @ {B.shape} = {(A @ B).shape}")
    print(f"   A.T 形状: {A.T.shape}")
    print(f"   A * A (逐元素): 形状 {(A * A).shape}")

    print(f"\n4. 常用聚合操作")
    data = rng.standard_normal((3, 4))
    print(f"   data = \n{data}")
    print(f"   data.sum() = {data.sum():.4f}")
    print(f"   data.sum(axis=0) = {data.sum(axis=0)} (沿行方向压缩)")
    print(f"   data.sum(axis=1) = {data.sum(axis=1)} (沿列方向压缩)")
    print(f"   data.mean(axis=0) = {data.mean(axis=0)}")
    print(f"   data.std(axis=0) = {data.std(axis=0)}")

    print(f"\n5. 切片与视图")
    arr = np.arange(12).reshape(3, 4)
    print(f"   arr = \n{arr}")
    print(f"   arr[0:2, 1:3] = \n{arr[0:2, 1:3]} (视图, 共享内存)")
    sliced = arr[0:2, 1:3]
    sliced[0, 0] = -99
    print(f"   修改视图后 arr = \n{arr}")
    print(f"   视图修改影响原数组!")

    arr2 = np.arange(12).reshape(3, 4)
    fancy = arr2[[0, 2], [1, 3]]
    print(f"   花式索引 arr2[[0,2],[1,3]] = {fancy} (拷贝)")
    print(f"   花式索引是拷贝, 修改不影响原数组")

    print(f"\n6. 布尔索引")
    arr3 = np.array([1, -2, 3, -4, 5])
    mask = arr3 > 0
    print(f"   arr3 = {arr3}")
    print(f"   arr3 > 0 = {arr3[mask]}")
    print(f"   取反: arr3[~mask] = {arr3[~mask]}")

    print(f"\n7. 广播的实际应用 - 中心化")
    M = np.arange(12).reshape(3, 4).astype(float)
    print(f"   原矩阵 M = \n{M}")
    row_mean = M.mean(axis=0)
    print(f"   行均值 row_mean = {row_mean}")
    M_centered = M - row_mean
    print(f"   中心化后 = \n{M_centered}")
    print(f"   验证: 每列均值 ≈ 0: {M_centered.mean(axis=0)}")


if __name__ == "__main__":
    test_numpy_ops()