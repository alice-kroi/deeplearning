import numpy as np

try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    _HAS_MPL = True
except ImportError:
    _HAS_MPL = False


def _check_mpl():
    if not _HAS_MPL:
        raise ImportError("matplotlib 未安装, 无法生成可视化图表")


def plot_gradient_descent_path():
    _check_mpl()
    def f(x, y):
        return x ** 2 + y ** 2

    def grad(x, y):
        return np.array([2 * x, 2 * y])

    x = np.linspace(-4, 4, 100)
    y = np.linspace(-4, 4, 100)
    X, Y = np.meshgrid(x, y)
    Z = f(X, Y)

    fig, ax = plt.subplots(figsize=(8, 6))
    cs = ax.contour(X, Y, Z, levels=20, cmap='viridis')
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_title('梯度下降路径 (等高线图)')

    x0 = np.array([3.0, 3.0])
    lr = 0.1
    path = [x0.copy()]
    for _ in range(50):
        g = grad(*path[-1])
        x_new = path[-1] - lr * g
        path.append(x_new.copy())
        if np.linalg.norm(x_new - path[-2]) < 1e-6:
            break

    path = np.array(path)
    ax.plot(path[:, 0], path[:, 1], 'r-o', markersize=4, label='GD 路径')
    ax.plot(path[0, 0], path[0, 1], 'go', markersize=10, label='起点')
    ax.plot(path[-1, 0], path[-1, 1], 'r*', markersize=15, label='终点')
    ax.legend()
    plt.savefig('gd_path.png', dpi=100, bbox_inches='tight')
    plt.close()
    print("已保存: gd_path.png")


def plot_learning_rate_effect():
    _check_mpl()
    def f(x):
        return x ** 2

    def grad(x):
        return 2 * x

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    x0 = 5.0
    for idx, lr in enumerate([0.01, 0.3, 1.01]):
        x = np.linspace(-6, 6, 100)
        axes[idx].plot(x, f(x), 'b-', alpha=0.5)

        x_val = x0
        path_y = [f(x_val)]
        for _ in range(20):
            x_val = x_val - lr * grad(x_val)
            path_y.append(f(x_val))

        axes[idx].plot(x_val, f(x_val), 'r*', markersize=15)
        axes[idx].set_title(f'lr={lr}')
        axes[idx].set_xlabel('x')
        axes[idx].set_ylabel('f(x)')
        axes[idx].set_ylim(-10, 40)

    plt.suptitle('学习率对梯度下降的影响')
    plt.tight_layout()
    plt.savefig('lr_effect.png', dpi=100, bbox_inches='tight')
    plt.close()
    print("已保存: lr_effect.png")


def plot_rosenbrock():
    _check_mpl()
    def rosenbrock(x, y):
        return (1 - x) ** 2 + 100 * (y - x ** 2) ** 2

    x = np.linspace(-2, 2, 200)
    y = np.linspace(-1, 3, 200)
    X, Y = np.meshgrid(x, y)
    Z = rosenbrock(X, Y)

    fig, ax = plt.subplots(figsize=(8, 6))
    levels = np.logspace(-1, 4, 20)
    cs = ax.contour(X, Y, Z, levels=levels, cmap='viridis')
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_title('Rosenbrock 函数 (香蕉函数) - 收敛困难')
    ax.plot(1, 1, 'r*', markersize=15, label='最小点 (1,1)')
    ax.legend()
    ax.set_xlim(-2, 2)
    ax.set_ylim(-1, 3)
    plt.savefig('rosenbrock.png', dpi=100, bbox_inches='tight')
    plt.close()
    print("已保存: rosenbrock.png")


def show_all():
    if not _HAS_MPL:
        print("matplotlib 未安装, 跳过可视化生成")
        return
    print("生成可视化图表...")
    plot_gradient_descent_path()
    plot_learning_rate_effect()
    plot_rosenbrock()
    print("所有可视化图表已生成完毕！")


if __name__ == "__main__":
    show_all()