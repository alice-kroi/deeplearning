# -*- coding: utf-8 -*-
"""
微积分与梯度 —— 配套代码
课程：math/02-微积分与梯度
说明：演示导数/偏导/梯度/链式法则的数值与符号计算，并实现梯度下降。
运行：python 02-微积分与梯度.py
"""

import numpy as np

np.set_printoptions(precision=4, suppress=True)


def section(title: str) -> None:
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)


# ============================================================
# 1. 数值导数：用差分近似一阶导数
# ============================================================
section("1. 数值导数（差分法）")


def f(x):
    """被求导函数: f(x) = x^2 + sin(x)"""
    return x ** 2 + np.sin(x)


def df_analytic(x):
    """解析导数: f'(x) = 2x + cos(x)"""
    return 2 * x + np.cos(x)


def numerical_derivative(func, x, h=1e-5):
    """中心差分法计算 func 在 x 处的导数。"""
    return (func(x + h) - func(x - h)) / (2 * h)


x0 = 1.0
print(f"f(x)  = x^2 + sin(x)")
print(f"f'({x0}) 解析值   = {df_analytic(x0):.6f}")
print(f"f'({x0}) 中心差分 = {numerical_derivative(f, x0):.6f}")
print(f"绝对误差         = {abs(df_analytic(x0) - numerical_derivative(f, x0)):.2e}")

# 不同步长 h 的影响：太大截断误差大，太小舍入误差大
print("\n步长 h 对数值导数精度的影响:")
for h in [1e-1, 1e-3, 1e-5, 1e-8, 1e-12]:
    err = abs(df_analytic(x0) - numerical_derivative(f, x0, h=h))
    print(f"  h={h:<10} 误差={err:.2e}")

# ============================================================
# 2. 偏导数与梯度
# ============================================================
section("2. 偏导数与梯度")


def g(x, y):
    """二元函数: g(x, y) = x^2 + 3*y^2 + x*y"""
    return x ** 2 + 3 * y ** 2 + x * y


def grad_g(x, y):
    """梯度: ∇g = [∂g/∂x, ∂g/∂y] = [2x + y, 6y + x]"""
    return np.array([2 * x + y, 6 * y + x])


def numerical_grad(func, point, h=1e-5):
    """对多变量函数用差分法逐个分量求偏导，组成梯度向量。"""
    point = np.asarray(point, dtype=float)
    grad = np.zeros_like(point)
    for i in range(len(point)):
        d = np.zeros_like(point)
        d[i] = h
        grad[i] = (func(*(point + d)) - func(*(point - d))) / (2 * h)
    return grad


p = np.array([1.0, 2.0])
print(f"g(x,y) = x^2 + 3y^2 + xy")
print(f"在点 {p} 处：")
print(f"  解析梯度   = {grad_g(*p)}")
print(f"  数值梯度   = {numerical_grad(g, p)}")
print("  梯度方向是函数值上升最快的方向；负梯度方向是最速下降方向")

# ============================================================
# 3. 链式法则
# ============================================================
section("3. 链式法则")


# 复合函数：z = (sin(y))^2，其中 y = x^2 + 1
# 解析：dz/dx = 2 sin(y) * cos(y) * 2x
def chain_analytic(x):
    y = x ** 2 + 1
    return 2 * np.sin(y) * np.cos(y) * 2 * x


def chain_value(x):
    """计算复合函数值（用于数值差分）。"""
    y = x ** 2 + 1
    return np.sin(y) ** 2


x0 = 1.5
print("复合函数 z = sin^2(y),  y = x^2 + 1")
print(f"dz/dx 在 x={x0} 处：")
print(f"  解析（链式法则）= {chain_analytic(x0):.6f}")
print(f"  数值（差分）    = {numerical_derivative(chain_value, x0):.6f}")
print("链式法则：dz/dx = dz/dy · dy/dx，是反向传播的数学基础")

# ============================================================
# 4. 雅可比矩阵
# ============================================================
section("4. 雅可比矩阵")


# 向量值函数 F: R^2 -> R^2
# F(x, y) = [x^2 + y,  sin(x) + y^3]
def F(vec):
    x, y = vec
    return np.array([x ** 2 + y, np.sin(x) + y ** 3])


def jacobian(F, point, h=1e-5):
    """数值计算向量值函数 F 在 point 处的雅可比矩阵 (n_outputs x n_inputs)。"""
    point = np.asarray(point, dtype=float)
    out0 = F(point)
    J = np.zeros((len(out0), len(point)))
    for i in range(len(point)):
        d = np.zeros_like(point)
        d[i] = h
        J[:, i] = (F(point + d) - F(point - d)) / (2 * h)
    return J


pt = np.array([1.0, 2.0])
J_num = jacobian(F, pt)
# 解析雅可比: [[2x, 1], [cos(x), 3y^2]]
J_ana = np.array([[2 * pt[0], 1.0],
                  [np.cos(pt[0]), 3 * pt[1] ** 2]])
print("F(x, y) = [x^2 + y,  sin(x) + y^3]")
print(f"在 {pt} 处的雅可比矩阵（数值）:\n{J_num}")
print(f"在 {pt} 处的雅可比矩阵（解析）:\n{J_ana}")
print(f"误差 = {np.max(np.abs(J_num - J_ana)):.2e}")

# ============================================================
# 5. 梯度下降数值示例：最小化 g(x, y) = x^2 + 3y^2 + xy
# ============================================================
section("5. 梯度下降数值示例")


def gradient_descent(grad_fn, x0, lr=0.1, n_iter=50, tol=1e-6):
    """通用梯度下降：沿负梯度方向迭代。"""
    x = np.array(x0, dtype=float)
    history = [x.copy()]
    for i in range(n_iter):
        g = grad_fn(*x)
        x_new = x - lr * g
        history.append(x_new.copy())
        if np.linalg.norm(x_new - x) < tol:
            print(f"  在第 {i + 1} 步收敛")
            break
        x = x_new
    return x, np.array(history)


print("目标函数: g(x, y) = x^2 + 3y^2 + xy")
print("解析最优解: x*=0, y*=0 (g=0)\n")

# 不同学习率对比
for lr in [0.05, 0.1, 0.3, 0.5]:
    x_opt, hist = gradient_descent(grad_g, x0=[3.0, 3.0], lr=lr, n_iter=80)
    g_vals = [g(*p) for p in hist]
    print(f"学习率 lr={lr}: 终点=({x_opt[0]:.4f}, {x_opt[1]:.4f}), "
          f"g={g(*x_opt):.6e}, 迭代次数={len(hist) - 1}")

print("\n观察: 学习率过小收敛慢，过大会震荡甚至发散")

# 学习率过大的发散示例
print("\n学习率过大会发散:")
x_bad, hist_bad = gradient_descent(grad_g, x0=[3.0, 3.0], lr=0.7, n_iter=10)
print(f"  起点 g={g(*hist_bad[0]):.2e} → 10步后 g={g(*hist_bad[-1]):.2e}")

# ============================================================
# 6. 二阶信息：海森矩阵（仅展示，深度学习很少直接用）
# ============================================================
section("6. 海森矩阵（二阶导数）")


def hessian_g(x, y):
    """g(x,y)=x^2+3y^2+xy 的海森矩阵: [[2,1],[1,6]]（常数）"""
    return np.array([[2.0, 1.0],
                     [1.0, 6.0]])


def numerical_hessian(func, point, h=1e-4):
    """数值计算二阶偏导矩阵。"""
    point = np.asarray(point, dtype=float)
    n = len(point)
    H = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            di = np.zeros(n); di[i] = h
            dj = np.zeros(n); dj[j] = h
            H[i, j] = (func(*(point + di + dj)) - func(*(point + di - dj))
                       - func(*(point - di + dj)) + func(*(point - di - dj))) / (4 * h * h)
    return H


H_num = numerical_hessian(g, p)
H_ana = hessian_g(*p)
print(f"g 在 {p} 处的海森矩阵（数值）:\n{H_num}")
print(f"g 在 {p} 处的海森矩阵（解析）:\n{H_ana}")
print(f"特征值 = {np.linalg.eigvalsh(H_ana)}")
print("特征值均 > 0 → 海森矩阵正定 → 函数为凸 → 有唯一全局最优")

print("\n运行完毕 ✅")
