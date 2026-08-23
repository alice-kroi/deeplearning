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


def plot_vector_addition():
    _check_mpl()
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.quiver(0, 0, 3, 1, angles='xy', scale_units='xy', scale=1,
              color='blue', label='向量 u')
    ax.quiver(0, 0, 1, 3, angles='xy', scale_units='xy', scale=1,
              color='red', label='向量 v')
    ax.quiver(0, 0, 4, 4, angles='xy', scale_units='xy', scale=1,
              color='green', label='u + v')
    ax.quiver(3, 1, 1, 3, angles='xy', scale_units='xy', scale=1,
              color='red', alpha=0.5)
    ax.set_xlim(-1, 6)
    ax.set_ylim(-1, 6)
    ax.set_aspect('equal')
    ax.legend()
    ax.set_title('向量加法的平行四边形法则')
    plt.savefig('vector_addition.png', dpi=100, bbox_inches='tight')
    plt.close()
    print("已保存: vector_addition.png")


def plot_transformation():
    _check_mpl()
    theta = np.pi / 4
    R = np.array([[np.cos(theta), -np.sin(theta)],
                   [np.sin(theta), np.cos(theta)]])

    fig, ax = plt.subplots(figsize=(6, 6))
    v = np.array([2.0, 0.0])
    v_rot = R @ v

    ax.quiver(0, 0, v[0], v[1], angles='xy', scale_units='xy', scale=1,
              color='blue', label='原向量 v')
    ax.quiver(0, 0, v_rot[0], v_rot[1], angles='xy', scale_units='xy', scale=1,
              color='red', label='旋转后 R·v')

    ax.set_xlim(-1, 3)
    ax.set_ylim(-1, 3)
    ax.set_aspect('equal')
    ax.legend()
    ax.set_title('矩阵乘法 = 线性变换 (旋转 45°)')
    plt.savefig('transformation.png', dpi=100, bbox_inches='tight')
    plt.close()
    print("已保存: transformation.png")


def plot_svd_geometry():
    _check_mpl()
    A = np.array([[3.0, 1.0], [1.0, 3.0]])
    U, s, Vt = np.linalg.svd(A)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    theta = np.linspace(0, 2 * np.pi, 100)
    circle = np.column_stack([np.cos(theta), np.sin(theta)])

    axes[0].plot(circle[:, 0], circle[:, 1], 'b-', alpha=0.5, label='单位圆')
    axes[0].set_title('原空间')
    axes[0].set_aspect('equal')
    axes[0].legend()

    rotated = circle @ Vt.T
    axes[1].plot(rotated[:, 0], rotated[:, 1], 'g-', alpha=0.5, label='V^T 旋转')
    axes[1].set_title('步骤1: V^T 旋转对齐')
    axes[1].set_aspect('equal')
    axes[1].legend()

    scaled = rotated @ np.diag(s)
    final = scaled @ U.T
    axes[2].plot(final[:, 0], final[:, 1], 'r-', alpha=0.5, label='最终 A 变换')
    axes[2].set_title('步骤2+3: 缩放 + U 旋转')
    axes[2].set_aspect('equal')
    axes[2].legend()

    plt.suptitle('SVD 几何意义: A = U Σ V^T')
    plt.savefig('svd_geometry.png', dpi=100, bbox_inches='tight')
    plt.close()
    print("已保存: svd_geometry.png")


def plot_low_rank():
    _check_mpl()
    rng = np.random.RandomState(42)
    D = rng.randn(8, 6)

    fig, axes = plt.subplots(1, 5, figsize=(18, 4))

    axes[0].imshow(D, cmap='gray', aspect='auto')
    axes[0].set_title('原图 (秩=6)')
    axes[0].axis('off')

    U, s, Vt = np.linalg.svd(D, full_matrices=False)
    for i, k in enumerate([1, 2, 3, 6], 1):
        D_k = U[:, :k] @ np.diag(s[:k]) @ Vt[:k, :]
        axes[i].imshow(D_k, cmap='gray', aspect='auto')
        err = np.linalg.norm(D - D_k) / np.linalg.norm(D)
        axes[i].set_title(f'k={k}\n误差={err:.2f}')
        axes[i].axis('off')

    plt.suptitle('SVD 低秩近似')
    plt.tight_layout()
    plt.savefig('low_rank_approx.png', dpi=100, bbox_inches='tight')
    plt.close()
    print("已保存: low_rank_approx.png")


def show_all():
    if not _HAS_MPL:
        print("matplotlib 未安装, 跳过可视化生成")
        return
    print("生成可视化图表...")
    plot_vector_addition()
    plot_transformation()
    plot_svd_geometry()
    plot_low_rank()
    print("所有可视化图表已生成完毕！")


if __name__ == "__main__":
    show_all()