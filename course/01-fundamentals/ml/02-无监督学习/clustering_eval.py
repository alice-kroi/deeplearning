import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.datasets import make_blobs, make_moons
from sklearn.preprocessing import StandardScaler


def elbow_method(X, k_range=range(1, 11)):
    inertias = []
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        km.fit(X)
        inertias.append(km.inertia_)
    return inertias, list(k_range)


def silhouette_analysis(X, k_range=range(2, 11)):
    scores = []
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X)
        score = silhouette_score(X, labels)
        scores.append(score)
    return scores, list(k_range)


def test_clustering_eval():
    print("=" * 50)
    print("聚类评估演示")
    print("=" * 50)

    X, y_true = make_blobs(
        n_samples=300, centers=3, n_features=2,
        cluster_std=1.0, random_state=42
    )
    X_scaled = StandardScaler().fit_transform(X)

    print(f"\n数据集: 3簇, 2特征, 300样本")

    print(f"\n1. 肘部法则 (Inertia vs K)")
    inertias, ks = elbow_method(X_scaled)
    for k, inertia in zip(ks, inertias):
        print(f"   K={k:>2}: inertia = {inertia:.4f}")
    print(f"   观察: K=3 处出现'肘部' (下降骤缓)")

    print(f"\n2. 轮廓系数 (Silhouette Score)")
    sil_scores, sil_ks = silhouette_analysis(X_scaled)
    for k, score in zip(sil_ks, sil_scores):
        print(f"   K={k:>2}: silhouette = {score:.4f}")
    best_k = sil_ks[np.argmax(sil_scores)]
    print(f"   最佳 K = {best_k} (轮廓系数最高: {max(sil_scores):.4f})")
    print(f"   轮廓系数范围 [-1, 1], 越接近 1 越好")

    print(f"\n3. Davies-Bouldin 指数")
    for k in range(2, 8):
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X_scaled)
        db = davies_bouldin_score(X_scaled, labels)
        print(f"   K={k}: DB = {db:.4f}")
    print(f"   DB 指数越小越好")

    print(f"\n4. 非球形簇的评估")
    X_moons, _ = make_moons(n_samples=300, noise=0.15, random_state=42)
    X_moons_scaled = StandardScaler().fit_transform(X_moons)

    for k in [2, 3]:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X_moons_scaled)
        sil = silhouette_score(X_moons_scaled, labels)
        print(f"   make_moons, K={k}: silhouette={sil:.4f}")
    print(f"   K-Means 对月牙数据效果差 (球形假设不满足)")

    print(f"\n5. 评估指标小结")
    print(f"   - 肘部法则: 简单直观, 但主观性强")
    print(f"   - 轮廓系数: 不依赖真实标签, 是无监督评估金标准")
    print(f"   - Davies-Bouldin: 簇间距离与簇内距离的比值")
    print(f"   - 无标签时, 以上指标可辅助选 K")


if __name__ == "__main__":
    test_clustering_eval()