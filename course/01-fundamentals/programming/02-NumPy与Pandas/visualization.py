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


def plot_vectorization_speedup():
    _check_mpl()
    methods = ['Python 循环', 'NumPy 向量化']
    times = [10.0, 0.001]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(methods, times, color=['steelblue', 'coral'], log=True)
    ax.set_ylabel('时间 (秒, 对数刻度)')
    ax.set_title('向量化 vs 循环 性能对比 (100万元素点积)')
    for bar, t in zip(bars, times):
        ax.text(bar.get_x() + bar.get_width() / 2., bar.get_height(),
                f'{t:.3f}s', ha='center', va='bottom')
    plt.savefig('vectorization_speedup.png', dpi=100, bbox_inches='tight')
    plt.close()
    print("已保存: vectorization_speedup.png")


def plot_broadcasting_diagram():
    _check_mpl()
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    M = np.arange(12).reshape(3, 4)
    row = np.array([10, 20, 30, 40])

    axes[0].imshow(M, cmap='Blues', aspect='auto')
    axes[0].set_title('矩阵 M (3,4)')
    axes[0].set_xticks(range(4))
    axes[0].set_yticks(range(3))

    axes[1].imshow(row.reshape(1, -1), cmap='Reds', aspect='auto')
    axes[1].set_title('行向量 (4,) → (1,4)')
    axes[1].set_xticks(range(4))

    result = M + row
    axes[2].imshow(result, cmap='Greens', aspect='auto')
    axes[2].set_title('广播结果 (3,4)')
    axes[2].set_xticks(range(4))
    axes[2].set_yticks(range(3))

    plt.suptitle('广播可视化: 矩阵 + 行向量')
    plt.tight_layout()
    plt.savefig('broadcasting_viz.png', dpi=100, bbox_inches='tight')
    plt.close()
    print("已保存: broadcasting_viz.png")


def plot_axis_diagram():
    _check_mpl()
    data = np.arange(12).reshape(3, 4)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    axes[0].imshow(data, cmap='viridis', aspect='auto')
    axes[0].set_title('原数据 (3×4)')
    axes[0].set_xticks(range(4))
    axes[0].set_yticks(range(3))
    for i in range(3):
        for j in range(4):
            axes[0].text(j, i, str(data[i, j]), ha='center', va='center', color='white')

    row_sums = data.sum(axis=0)
    axes[1].imshow(row_sums.reshape(1, -1), cmap='viridis', aspect='auto')
    axes[1].set_title(f'sum(axis=0): 沿行压缩 → {row_sums}')
    axes[1].set_xticks(range(4))

    col_sums = data.sum(axis=1)
    axes[2].imshow(col_sums.reshape(-1, 1), cmap='viridis', aspect='auto')
    axes[2].set_title(f'sum(axis=1): 沿列压缩 → {col_sums}')
    axes[2].set_yticks(range(3))

    plt.suptitle('axis 口诀可视化')
    plt.tight_layout()
    plt.savefig('axis_diagram.png', dpi=100, bbox_inches='tight')
    plt.close()
    print("已保存: axis_diagram.png")


def show_all():
    if not _HAS_MPL:
        print("matplotlib 未安装, 跳过可视化生成")
        return
    print("生成可视化图表...")
    plot_vectorization_speedup()
    plot_broadcasting_diagram()
    plot_axis_diagram()
    print("所有可视化图表已生成完毕！")


if __name__ == "__main__":
    show_all()