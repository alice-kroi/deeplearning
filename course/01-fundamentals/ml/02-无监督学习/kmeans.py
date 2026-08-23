import numpy as np
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs, make_moons


def kmeans_fromscratch(X, k, max_iter=100, tol=1e-4, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X), size=k, replace=False)
    centroids = X[idx].copy()

    for it in range(max_iter):
        dists = np.linalg.norm(X[:, None, :] - centroids[None, :, :], axis=2)
        labels = dists.argmin(axis=1)

        new_centroids = np.array([
            X[labels == j].mean(axis=0) if np.sum(labels == j) > 0
            else X[rng.integers(len(X))]
            for j in range(k)
        ])

        if np.linalg.norm(new_centroids - centroids) < tol:
            print(f"  收敛于第 {it + 1} 次迭代")
            break
        centroids = new_centroids

    return labels, centroids


def test_kmeans():
    print("=" * 50)
    print("K-Means 聚类演示")
    print("=" * 50)

    print(f"\n1. 手写 K-Means vs sklearn")
    X, y_true = make_blobs(
        n_samples=300, centers=3, n_features=2,
        cluster_std=1.0, random_state=42
    )

    labels_manual, centroids_manual = kmeans_fromscratch(X, k=3, seed=42)
    print(f"   手写 K-Means 簇心:\n   {centroids_manual}")

    km = KMeans(n_clusters=3, random_state=42, n_init=10)
    labels_sk = km.fit_predict(X)
    print(f"   sklearn K-Means 簇心:\n   {km.cluster_centers_}")

    print(f"\n2. K-Means 的迭代过程")
    X2, _ = make_blobs(
        n_samples=100, centers=3, n_features=2,
        cluster_std=0.8, random_state=42
    )

    rng = np.random.default_rng(42)
    idx = rng.choice(len(X2), size=3, replace=False)
    centroids = X2[idx].copy()

    for it in range(10):
        dists = np.linalg.norm(X2[:, None, :] - centroids[None, :, :], axis=2)
        labels = dists.argmin(axis=1)
        new_centroids = np.array([X2[labels == j].mean(axis=0) for j in range(3)])
        shift = np.linalg.norm(new_centroids - centroids)
        centroids = new_centroids
        if shift < 1e-4:
            print(f"   迭代 {it + 1}: 簇心稳定 (位移={shift:.6f})")
            break
        if it < 5 or it % 2 == 0:
            print(f"   迭代 {it + 1}: 簇心位移={shift:.4f}")

    print(f"\n3. K-Means 的局限 - 非球形簇")
    X_moons, y_moons = make_moons(n_samples=300, noise=0.15, random_state=42)
    km_moons = KMeans(n_clusters=2, random_state=42, n_init=10)
    labels_moons = km_moons.fit_predict(X_moons)
    print(f"   make_moons 月牙数据:")
    print(f"   K-Means 簇心: {km_moons.cluster_centers_}")
    print(f"   K-Means 假设球形簇, 对月牙数据效果差")

    print(f"\n4. 多次初始化 (n_init)")
    for n_init in [1, 5, 10]:
        km = KMeans(n_clusters=3, random_state=42, n_init=n_init)
        km.fit(X)
        print(f"   n_init={n_init}: inertia={km.inertia_:.4f}")

    print(f"\n5. K-Means 小结")
    print(f"   优点: 简单、快、可扩展")
    print(f"   缺点: 需预设 K、假设球形簇、对初始簇心敏感")
    print(f"         对异常值敏感、标签编号任意")


if __name__ == "__main__":
    test_kmeans()