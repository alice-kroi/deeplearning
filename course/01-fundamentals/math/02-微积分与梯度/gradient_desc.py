import numpy as np


def gradient_descent(grad_fn, x0, lr=0.1, n_iter=50, tol=1e-6):
    x = np.array(x0, dtype=float)
    path = [x.copy()]
    for i in range(n_iter):
        g = np.asarray(grad_fn(*x), dtype=float)
        x_new = x - lr * g
        path.append(x_new.copy())
        if np.linalg.norm(x_new - x) < tol:
            print(f"  收敛于第 {i + 1} 次迭代")
            break
        x = x_new
    return x, np.array(path)


def sgd(grad_fn, x0, lr=0.01, n_iter=100, tol=1e-6):
    x = np.array(x0, dtype=float)
    path = [x.copy()]
    for i in range(n_iter):
        g = np.asarray(grad_fn(*x), dtype=float)
        noise = np.random.RandomState(i).normal(0, 0.1, size=x.shape)
        x_new = x - lr * (g + noise)
        path.append(x_new.copy())
        if np.linalg.norm(x_new - x) < tol:
            break
        x = x_new
    return x, np.array(path)


def momentum_gd(grad_fn, x0, lr=0.1, momentum=0.9, n_iter=50, tol=1e-6):
    x = np.array(x0, dtype=float)
    v = np.zeros_like(x)
    path = [x.copy()]
    for i in range(n_iter):
        g = np.asarray(grad_fn(*x), dtype=float)
        v = momentum * v + g
        x_new = x - lr * v
        path.append(x_new.copy())
        if np.linalg.norm(x_new - x) < tol:
            break
        x = x_new
    return x, np.array(path)


def test_gradient_descent():
    print("=" * 50)
    print("梯度下降演示")
    print("=" * 50)

    def quadratic(x, y):
        return x ** 2 + y ** 2

    def quadratic_grad(x, y):
        return np.array([2 * x, 2 * y])

    print(f"\n函数 f(x,y) = x^2 + y^2")
    print(f"最小点: (0, 0)")

    x0 = [3.0, 3.0]
    print(f"\n初始点: {x0}")

    for lr in [0.01, 0.1, 0.3]:
        result, path = gradient_descent(quadratic_grad, x0, lr=lr, n_iter=100)
        print(f"  lr={lr}: 最终位置 = [{result[0]:.6f}, {result[1]:.6f}], "
              f"迭代次数 = {len(path)-1}")

    print(f"\n学习率影响总结:")
    print(f"  lr 太小 → 收敛慢")
    print(f"  lr 适中 → 平稳收敛")
    print(f"  lr 太大 → 可能震荡甚至发散")

    print(f"\n带动量的梯度下降 (momentum=0.9):")
    result_m, path_m = momentum_gd(quadratic_grad, x0, lr=0.01, momentum=0.9)
    print(f"  最终位置 = [{result_m[0]:.6f}, {result_m[1]:.6f}]")

    print(f"\nSGD (带随机噪声):")
    result_s, path_s = sgd(quadratic_grad, x0, lr=0.01, n_iter=500)
    print(f"  最终位置 = [{result_s[0]:.6f}, {result_s[1]:.6f}]")
    print(f"  SGD 因噪声在最优点附近震荡")

    def rosenbrock(x, y):
        return (1 - x) ** 2 + 100 * (y - x ** 2) ** 2

    def rosenbrock_grad(x, y):
        dx = -2 * (1 - x) - 400 * x * (y - x ** 2)
        dy = 200 * (y - x ** 2)
        return np.array([dx, dy])

    print(f"\nRosenbrock 函数 (香蕉函数)")
    print(f"  f(x,y) = (1-x)^2 + 100(y-x^2)^2")
    print(f"  最小点: (1, 1)")

    x0_rosen = [-1.5, 1.5]
    result_r, path_r = gradient_descent(rosenbrock_grad, x0_rosen, lr=0.001, n_iter=2000)
    print(f"  初始点: {x0_rosen}")
    print(f"  lr=0.001, n_iter=2000")
    print(f"  最终位置 = [{result_r[0]:.6f}, {result_r[1]:.6f}]")
    print(f"  Rosenbrock 函数收敛慢 (狭窄弯曲的峡谷)")


if __name__ == "__main__":
    test_gradient_descent()