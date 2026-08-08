# -*- coding: utf-8 -*-
"""
线性代数基础 —— 配套代码
课程：math/01-线性代数基础
说明：使用 NumPy 演示向量/矩阵运算、转置、逆、特征值与特征向量、SVD。
运行：python 01-线性代数基础.py
"""

import numpy as np

np.set_printoptions(precision=4, suppress=True)


def section(title: str) -> None:
    """打印分节标题，便于阅读控制台输出。"""
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)


# ============================================================
# 1. 向量运算
# ============================================================
section("1. 向量运算")

# 一维数组视为向量
u = np.array([1.0, 2.0, 3.0])
v = np.array([4.0, 5.0, 6.0])

print("u        =", u)
print("v        =", v)
print("u + v    =", u + v)              # 向量加法
print("u - v    =", u - v)              # 向量减法
print("3 * u    =", 3 * u)              # 标量乘法
print("u · v    =", np.dot(u, v))       # 内积(点积)
print("u * v    =", u * v)              # 逐元素乘(Hadamard 积)
print("||u||_2  =", np.linalg.norm(u))  # L2 范数
print("||v||_1  =", np.linalg.norm(v, ord=1))  # L1 范数

# 余弦相似度：衡量两向量方向上的接近程度
cos_sim = np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v))
print("cos(u,v) =", cos_sim)

# ============================================================
# 2. 矩阵运算与转置
# ============================================================
section("2. 矩阵运算与转置")

A = np.array([[1.0, 2.0],
              [3.0, 4.0]])
B = np.array([[5.0, 6.0],
              [7.0, 8.0]])

print("A =\n", A)
print("B =\n", B)
print("A + B =\n", A + B)               # 矩阵加法
print("A @ B =\n", A @ B)               # 矩阵乘法(等价于 np.matmul)
print("A * B =\n", A * B)               # 逐元素乘
print("A^T =\n", A.T)                   # 转置
print("A 的迹 tr(A) =", np.trace(A))    # 迹 = 对角元素之和
print("det(A)        =", np.linalg.det(A))  # 行列式

# ============================================================
# 3. 矩阵的逆与求解线性方程组
# ============================================================
section("3. 矩阵的逆与线性方程组")

# 只有方阵且行列式非零时才可逆
A_inv = np.linalg.inv(A)
print("A^{-1} =\n", A_inv)
print("A @ A^{-1} =\n", A @ A_inv)      # 应为单位矩阵

# 求解 A x = b
b = np.array([5.0, 11.0])
x = np.linalg.solve(A, b)               # 推荐用法，比先求逆再乘更稳定
print("b        =", b)
print("x = A^-1 b =", x)
print("A @ x    =", A @ x)              # 验证：应等于 b

# 伪逆：处理非方阵或奇异矩阵
C = np.array([[1.0, 2.0, 3.0],
              [4.0, 5.0, 6.0]])         # 2x3 矩阵不可逆
C_pinv = np.linalg.pinv(C)
print("\nC =\n", C)
print("C^+ (伪逆) =\n", C_pinv)
print("C @ C^+ @ C ≈ C? ", np.allclose(C @ C_pinv @ C, C))

# ============================================================
# 4. 特征值与特征向量
# ============================================================
section("4. 特征值与特征向量")

# 对于方阵 A，若 A v = λ v，则 λ 为特征值，v 为对应特征向量
M = np.array([[4.0, -2.0],
              [1.0, 1.0]])
eigvals, eigvecs = np.linalg.eig(M)

print("M =\n", M)
print("特征值 λ   =", eigvals)
print("特征向量 V =\n", eigvecs)        # 每一列是一个特征向量

# 验证：M @ v_i ≈ λ_i * v_i
for i in range(len(eigvals)):
    v_i = eigvecs[:, i]
    lhs = M @ v_i
    rhs = eigvals[i] * v_i
    print(f"λ_{i}={eigvals[i]:.4f},  M v_{i} = {lhs},  λ v_{i} = {rhs},  相等? {np.allclose(lhs, rhs)}")

# 对称矩阵的特征值必为实数，且特征向量正交
S = np.array([[2.0, 1.0],
              [1.0, 2.0]])
w_s, v_s = np.linalg.eigh(S)            # eigh 专用于对称/厄米特矩阵
print("\n对称矩阵 S =\n", S)
print("eigh 特征值 =", w_s)
print("特征向量正交? V^T V =\n", v_s.T @ v_s)  # 应为单位矩阵

# ============================================================
# 5. 奇异值分解 (SVD)
# ============================================================
section("5. 奇异值分解 SVD")

# 任意矩阵 A 都可分解为 A = U Σ V^T
# U: 左奇异向量(方阵), Σ: 奇异值对角阵, V^T: 右奇异向量转置
D = np.array([[1.0, 0.0, 0.0, 0.0, 2.0],
              [0.0, 0.0, 3.0, 0.0, 0.0],
              [0.0, 0.0, 0.0, 0.0, 0.0],
              [0.0, 4.0, 0.0, 0.0, 0.0]])

U, s, Vt = np.linalg.svd(D, full_matrices=False)
print("D (4x5) =\n", D)
print("奇异值 σ        =", s)
print("U 的形状 =", U.shape, " V^T 的形状 =", Vt.shape)

# 用奇异值重构原矩阵
Sigma = np.diag(s)
D_reconstructed = U @ Sigma @ Vt
print("U Σ V^T ≈ D ? ", np.allclose(D_reconstructed, D))

# 低秩近似：只保留前 k 个最大奇异值
k = 1
D_lowrank = U[:, :k] @ Sigma[:k, :k] @ Vt[:k, :]
print(f"\n秩-{k} 近似（保留 {k} 个奇异值）= \n", D_lowrank)
print("Frobenius 误差 =", np.linalg.norm(D - D_lowrank, ord='fro'))

# ============================================================
# 6. 应用：主成分思想预览（用 SVD 求协方差最大方向）
# ============================================================
section("6. 应用预览：用 SVD 找数据主方向")

# 生成一些有相关性的二维数据
rng = np.random.default_rng(42)
data = rng.standard_normal((200, 2)) @ np.array([[2.0, 0.5],
                                                  [0.5, 0.8]]) + np.array([1.0, -1.0])

# 中心化后做 SVD，右奇异向量第一列即第一主成分方向
data_centered = data - data.mean(axis=0)
U_d, s_d, Vt_d = np.linalg.svd(data_centered, full_matrices=False)
print("数据形状          :", data.shape)
print("奇异值           =", s_d)
print("第一主成分方向    =", Vt_d[0])          # 数据方差最大的方向
print("第二主成分方向    =", Vt_d[1])
print("两方向正交?      ", np.allclose(Vt_d[0] @ Vt_d[1], 0))
print("总方差           =", np.sum(data_centered.var(axis=0)).round(4))
print("第一主成分解释比 =",
      (s_d[0] ** 2 / np.sum(s_d ** 2)).round(4))

print("\n运行完毕 ✅")
