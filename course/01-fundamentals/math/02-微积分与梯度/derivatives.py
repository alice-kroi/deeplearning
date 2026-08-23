import numpy as np


def numerical_derivative(func, x, h=1e-5):
    return (func(x + h) - func(x - h)) / (2 * h)


def numerical_forward_derivative(func, x, h=1e-5):
    return (func(x + h) - func(x)) / h


def numerical_second_derivative(func, x, h=1e-5):
    return (func(x + h) - 2 * func(x) + func(x - h)) / (h ** 2)


def numerical_grad(func, point, h=1e-5):
    point = np.asarray(point, dtype=float)
    grad = np.zeros_like(point)
    for i in range(len(point)):
        d = np.zeros_like(point)
        d[i] = h
        grad[i] = (func(*(point + d)) - func(*(point - d))) / (2 * h)
    return grad


def numerical_jacobian(func, point, h=1e-5):
    point = np.asarray(point, dtype=float)
    n = len(point)
    f0 = np.asarray(func(*point), dtype=float)
    m = len(f0)
    jac = np.zeros((m, n))
    for i in range(n):
        d = np.zeros_like(point)
        d[i] = h
        f_plus = np.asarray(func(*(point + d)), dtype=float)
        f_minus = np.asarray(func(*(point - d)), dtype=float)
        jac[:, i] = (f_plus - f_minus) / (2 * h)
    return jac


def numerical_hessian(func, point, h=1e-5):
    point = np.asarray(point, dtype=float)
    n = len(point)
    hess = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            d_i = np.zeros_like(point)
            d_i[i] = h
            d_j = np.zeros_like(point)
            d_j[j] = h
            hess[i, j] = (
                func(*(point + d_i + d_j))
                - func(*(point + d_i - d_j))
                - func(*(point - d_i + d_j))
                + func(*(point - d_i - d_j))
            ) / (4 * h * h)
    return hess


def test_derivatives():
    print("=" * 50)
    print("数值导数演示")
    print("=" * 50)

    def f(x):
        return x ** 2 + np.sin(x)

    def f_analytical(x):
        return 2 * x + np.cos(x)

    x = 1.0
    print(f"\n函数 f(x) = x^2 + sin(x)")
    print(f"解析导数 f'(x) = 2x + cos(x)")
    print(f"\n在 x = {x} 处:")
    print(f"  中心差分: {numerical_derivative(f, x):.8f}")
    print(f"  前向差分: {numerical_forward_derivative(f, x):.8f}")
    print(f"  解析值:   {f_analytical(x):.8f}")
    print(f"  中心差分误差: {abs(numerical_derivative(f, x) - f_analytical(x)):.2e}")
    print(f"  前向差分误差: {abs(numerical_forward_derivative(f, x) - f_analytical(x)):.2e}")
    print(f"  中心差分精度更高 (O(h^2) vs O(h))")

    def g(x):
        return np.exp(x)

    x2 = 0.5
    print(f"\n函数 g(x) = e^x")
    print(f"在 x = {x2} 处:")
    print(f"  二阶导数值: {numerical_second_derivative(g, x2):.8f}")
    print(f"  解析值 (e^x): {np.exp(x2):.8f}")
    print(f"  误差: {abs(numerical_second_derivative(g, x2) - np.exp(x2)):.2e}")

    def h(x, y):
        return x ** 2 + y ** 2 + x * y

    print(f"\n函数 h(x,y) = x^2 + y^2 + xy")
    point = (3.0, 2.0)
    grad = numerical_grad(h, point)
    print(f"在点 {point} 处的梯度: {grad}")
    print(f"  解析: ∂h/∂x = 2x + y = {2*point[0] + point[1]}")
    print(f"  解析: ∂h/∂y = 2y + x = {2*point[1] + point[0]}")

    print(f"\n雅可比矩阵演示 (向量值函数)")

    def vec_func(x, y):
        return [x + y, x * y, x ** 2 - y ** 2]

    jac = numerical_jacobian(vec_func, point)
    print(f"  雅可比矩阵 (3x2):")
    print(f"  {jac}")

    print(f"\n海森矩阵演示")
    hess = numerical_hessian(h, point)
    print(f"  海森矩阵 (2x2):")
    print(f"  {hess}")
    print(f"  解析: [[2,1],[1,2]]")


if __name__ == "__main__":
    test_derivatives()