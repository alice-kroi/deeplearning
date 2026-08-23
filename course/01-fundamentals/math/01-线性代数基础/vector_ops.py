import numpy as np


def vector_dot(u, v):
    u = np.asarray(u, dtype=float)
    v = np.asarray(v, dtype=float)
    return np.dot(u, v)


def vector_cross(u, v):
    u = np.asarray(u, dtype=float)
    v = np.asarray(v, dtype=float)
    return np.cross(u, v)


def vector_norm(v, ord=2):
    v = np.asarray(v, dtype=float)
    return np.linalg.norm(v, ord=ord)


def cosine_similarity(u, v):
    u = np.asarray(u, dtype=float)
    v = np.asarray(v, dtype=float)
    return np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v))


def hadamard_product(u, v):
    u = np.asarray(u, dtype=float)
    v = np.asarray(v, dtype=float)
    return u * v


def test_vector_ops():
    print("=" * 50)
    print("向量运算演示")
    print("=" * 50)

    u = np.array([1.0, 2.0, 3.0])
    v = np.array([4.0, 5.0, 6.0])

    print(f"\n向量 u = {u}")
    print(f"向量 v = {v}")

    print(f"\n1. 内积 (u·v): {vector_dot(u, v)}")
    print(f"   预期: 1×4 + 2×5 + 3×6 = 32")

    print(f"\n2. 叉积 (u×v): {vector_cross(u, v)}")
    print(f"   预期: [-3, 6, -3]")

    print(f"\n3. L2 范数 ||u||: {vector_norm(u):.4f}")
    print(f"   预期: sqrt(1+4+9) = {np.sqrt(14):.4f}")

    print(f"\n4. 余弦相似度: {cosine_similarity(u, v):.6f}")
    print(f"   预期: 正相关，接近 1")

    print(f"\n5. Hadamard 积 (逐元素乘): {hadamard_product(u, v)}")
    print(f"   预期: [4, 10, 18]")


if __name__ == "__main__":
    test_vector_ops()