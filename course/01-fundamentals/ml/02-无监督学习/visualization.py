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


def plot_kmeans_clustering():
    _check_mpl()
    from sklearn.datasets import make_blobs
    from sklearn.cluster import KMeans

    X, y_true = make_blobs(
        n_samples=300, centers=3, n_features=2,
        cluster_std=1.0, random_state=42
    )

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].scatter(X[:, 0], X[:, 1], c=y_true, cmap='viridis', s=20, alpha=0.6)
    axes[0].set_title('真实簇标签')
    axes[0].set_xlabel('特征 0')
    axes[0].set_ylabel('特征 1')

    km = KMeans(n_clusters=3, random_state=42, n_init=10)
    labels = km.fit_predict(X)
    axes[1].scatter(X[:, 0], X[:, 1], c=labels, cmap='viridis', s=20, alpha=0.6)
    axes[1].scatter(km.cluster_centers_[:, 0], km.cluster_centers_[:, 1],
                    c='red', marker='X', s=200, label='簇心')
    axes[1].set_title('K-Means 聚类结果')
    axes[1].legend()
    axes[1].set_xlabel('特征 0')
    axes[1].set_ylabel('特征 1')

    plt.suptitle('K-Means 聚类 vs 真实标签')
    plt.tight_layout()
    plt.savefig('kmeans_clustering.png', dpi=100, bbox_inches='tight')
    plt.close()
    print("已保存: kmeans_clustering.png")


def plot_elbow_method():
    _check_mpl()
    from sklearn.datasets import make_blobs
    from sklearn.cluster import KMeans

    X, _ = make_blobs(
        n_samples=300, centers=3, n_features=2,
        cluster_std=1.0, random_state=42
    )

    inertias = []
    K_range = range(1, 11)
    for k in K_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        km.fit(X)
        inertias.append(km.inertia_)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(list(K_range), inertias, 'bo-', linewidth=2, markersize=8)
    ax.set_xlabel('K (簇数)')
    ax.set_ylabel('Inertia (簇内平方和)')
    ax.set_title('肘部法则 - Inertia vs K')
    ax.axvline(x=3, color='red', linestyle='--', alpha=0.7, label='肘部 (K=3)')
    ax.legend()
    plt.savefig('elbow_method.png', dpi=100, bbox_inches='tight')
    plt.close()
    print("已保存: elbow_method.png")


def plot_pca_variance():
    _check_mpl()
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    rng = np.random.default_rng(42)
    Z = rng.standard_normal((200, 3))
    true_comps = rng.standard_normal((5, 3))
    X = Z @ true_comps.T + rng.standard_normal((200, 5)) * 0.1
    X_scaled = StandardScaler().fit_transform(X)

    pca = PCA()
    pca.fit(X_scaled)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].bar(range(1, len(pca.explained_variance_ratio_) + 1),
                pca.explained_variance_ratio_, color='steelblue')
    axes[0].set_xlabel('主成分')
    axes[0].set_ylabel('解释方差比')
    axes[0].set_title('各主成分的解释方差比')

    cumulative = np.cumsum(pca.explained_variance_ratio_)
    axes[1].plot(range(1, len(cumulative) + 1), cumulative, 'ro-', linewidth=2, markersize=8)
    axes[1].axhline(y=0.95, color='green', linestyle='--', alpha=0.7, label='95% 阈值')
    axes[1].set_xlabel('主成分数量')
    axes[1].set_ylabel('累计解释方差比')
    axes[1].set_title('累计解释方差')
    axes[1].legend()

    plt.suptitle('PCA 方差分析')
    plt.tight_layout()
    plt.savefig('pca_variance.png', dpi=100, bbox_inches='tight')
    plt.close()
    print("已保存: pca_variance.png")


def plot_pca_reconstruction():
    _check_mpl()
    from sklearn.decomposition import PCA
    from sklearn.datasets import load_iris
    from sklearn.preprocessing import StandardScaler

    iris = load_iris()
    X = iris.data
    X_scaled = StandardScaler().fit_transform(X)

    fig, axes = plt.subplots(1, 5, figsize=(20, 4))

    axes[0].bar(range(4), X_scaled.mean(axis=0), color='steelblue', alpha=0.7)
    axes[0].set_title('原数据 (4维)')
    axes[0].set_ylim(-2, 2)

    for i, k in enumerate([1, 2, 3, 4], 1):
        pca = PCA(n_components=k)
        X_red = pca.fit_transform(X_scaled)
        X_rec = pca.inverse_transform(X_red)
        axes[i].bar(range(4), X_rec.mean(axis=0), color='coral', alpha=0.7)
        err = np.linalg.norm(X_scaled - X_rec) / np.linalg.norm(X_scaled)
        axes[i].set_title(f'k={k}\n误差={err:.3f}')
        axes[i].set_ylim(-2, 2)

    plt.suptitle('PCA 重建对比 (Iris 数据集)')
    plt.tight_layout()
    plt.savefig('pca_reconstruction.png', dpi=100, bbox_inches='tight')
    plt.close()
    print("已保存: pca_reconstruction.png")


def show_all():
    if not _HAS_MPL:
        print("matplotlib 未安装, 跳过可视化生成")
        return
    print("生成可视化图表...")
    plot_kmeans_clustering()
    plot_elbow_method()
    plot_pca_variance()
    plot_pca_reconstruction()
    print("所有可视化图表已生成完毕！")


if __name__ == "__main__":
    show_all()