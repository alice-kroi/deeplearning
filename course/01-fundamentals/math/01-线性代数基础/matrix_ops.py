import numpy as np


def matrix_transpose(A):
    A = np.asarray(A, dtype=float)
    return A.T


def matrix_multiply(A, B):
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    return A @ B


def matrix_inverse(A):
    A = np.asarray(A, dtype=float)
    return np.linalg.inv(A)


def matrix_pseudo_inverse(A):
    A = np.asarray(A, dtype=float)
    return np.linalg.pinv(A)


def solve_linear_system(A, b):
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float)
    return np.linalg.solve(A, b)


def least_squares(X, y):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    return np.linalg.lstsq(X, y, rcond=None)


def svd_decomposition(A, full_matrices=False):
    A = np.asarray(A, dtype=float)
    return np.linalg.svd(A, full_matrices=full_matrices)


def low_rank_approx(A, k):
    A = np.asarray(A, dtype=float)
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    A_k = U[:, :k] @ np.diag(s[:k]) @ Vt[:k, :]
    return A_k


def test_matrix_ops():
    print("=" * 50)
    print("矩阵运算演示")
    print("=" * 50)

    A = np.array([[1.0, 2.0], [3.0, 4.0]])
    B = np.array([[2.0, 0.0], [1.0, 2.0]])

    print(f"\n矩阵 A = \n{A}")
    print(f"矩阵 B = \n{B}")

    print(f"\n1. 转置 A^T:\n{matrix_transpose(A)}")

    print(f"\n2. 矩阵乘法 A @ B:\n{matrix_multiply(A, B)}")
    print(f"   注意: 这是矩阵乘法，不是逐元素乘")

    print(f"\n3. 逆矩阵 A^(-1):\n{matrix_inverse(A)}")
    print(f"   验证 A @ A^(-1) ≈ I:\n{A @ matrix_inverse(A)}")

    print(f"\n4. 求解线性方程组 Ax = b")
    b = np.array([5.0, 6.0])
    x = solve_linear_system(A, b)
    print(f"   b = {b}")
    print(f"   解 x = {x}")
    print(f"   验证 Ax = {A @ x} ≈ {b}")

    print(f"\n5. 伪逆 (适用于非方阵)")
    C = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    print(f"   C = \n{C}")
    C_pinv = matrix_pseudo_inverse(C)
    print(f"   C^+ 形状: {C_pinv.shape}")
    print(f"   C @ C^+ @ C ≈ C: {np.allclose(C @ C_pinv @ C, C)}")

    print(f"\n6. SVD 分解 A = U Σ V^T")
    U, s, Vt = svd_decomposition(A)
    print(f"   左奇异向量 U:\n{U}")
    print(f"   奇异值 s: {s}")
    print(f"   右奇异向量 V^T:\n{Vt}")
    reconstructed = U @ np.diag(s) @ Vt
    print(f"   重构误差: {np.linalg.norm(reconstructed - A):.2e}")

    print(f"\n7. 低秩近似")
    D = np.random.RandomState(42).randn(5, 4)
    print(f"   原矩阵秩: {np.linalg.matrix_rank(D)}")
    for k in [1, 2, 3]:
        D_k = low_rank_approx(D, k)
        err = np.linalg.norm(D - D_k) / np.linalg.norm(D)
        print(f"   k={k}: 相对误差 = {err:.4f}")

    print(f"\n8. 最小二乘解")
    X = np.random.RandomState(0).randn(50, 2)
    true_w = np.array([1.5, -2.0])
    y = X @ true_w + 0.1 * np.random.RandomState(1).randn(50)
    X_b = np.c_[np.ones(50), X]
    w_ls, residuals, rank, sv = least_squares(X_b, y)
    print(f"   真实权重: {true_w}")
    print(f"   最小二乘估计: {w_ls[1:]}")


if __name__ == "__main__":
    test_matrix_ops()