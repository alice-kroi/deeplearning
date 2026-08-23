import numpy as np


def eigendecomp(A):
    A = np.asarray(A, dtype=float)
    return np.linalg.eig(A)


def eigendecomp_symmetric(A):
    A = np.asarray(A, dtype=float)
    return np.linalg.eigh(A)


def test_eigen():
    print("=" * 50)
    print("特征值分解演示")
    print("=" * 50)

    M = np.array([[4.0, 1.0], [2.0, 3.0]])

    print(f"\n矩阵 M = \n{M}")

    print(f"\n1. 特征分解 (eig)")
    eigvals, eigvecs = eigendecomp(M)
    print(f"   特征值: {eigvals}")
    print(f"   特征向量 (列):\n{eigvecs}")

    print(f"\n   验证: M @ v ≈ λ @ v")
    for i in range(len(eigvals)):
        v = eigvecs[:, i]
        lam = eigvals[i]
        lhs = M @ v
        rhs = lam * v
        print(f"   特征值 {lam.real:.2f}: 误差 = {np.linalg.norm(lhs - rhs):.2e}")

    S = np.array([[2.0, 1.0], [1.0, 2.0]])
    print(f"\n2. 对称矩阵特征分解 (eigh)")
    print(f"   S = \n{S}")
    eigvals_s, eigvecs_s = eigendecomp_symmetric(S)
    print(f"   特征值 (实数): {eigvals_s}")
    print(f"   特征向量 (正交矩阵):\n{eigvecs_s}")
    print(f"   正交性验证 V^T V = I:\n{eigvecs_s.T @ eigvecs_s}")

    print(f"\n3. 特征分解与 SVD 的关系")
    print(f"   对称矩阵 S = Q Λ Q^T 是一种特殊的 SVD")
    print(f"   奇异值 = 特征值的绝对值")
    U, s, Vt = np.linalg.svd(S, full_matrices=False)
    print(f"   SVD 奇异值: {s}")
    print(f"   |特征值|: {np.abs(eigvals_s)}")


if __name__ == "__main__":
    test_eigen()