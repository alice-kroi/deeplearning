import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


def pca_fromscratch(X, n_components):
    mean = X.mean(axis=0)
    X_centered = X - mean
    U, S, Vt = np.linalg.svd(X_centered, full_matrices=False)
    components = Vt[:n_components]
    explained_ratio = (S ** 2) / np.sum(S ** 2)
    X_reduced = X_centered @ components.T
    X_reconstructed = X_reduced @ components + mean
    return X_reduced, components, explained_ratio[:n_components], X_reconstructed, mean


def test_pca():
    print("=" * 50)
    print("主成分分析 (PCA) 演示")
    print("=" * 50)

    rng = np.random.default_rng(42)

    print(f"\n1. 手写 PCA vs sklearn")
    n_samples, n_features = 200, 5
    latent_dim = 3
    Z = rng.standard_normal((n_samples, latent_dim))
    true_components = rng.standard_normal((n_features, latent_dim))
    X = Z @ true_components.T + rng.standard_normal((n_samples, n_features)) * 0.1

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    n_components = 3
    X_red, comps, ratio, X_rec, mean = pca_fromscratch(X_scaled, n_components)
    print(f"   解释方差比 (前{n_components}个): {ratio}")
    print(f"   累计解释方差: {ratio.sum():.4f}")

    pca_sk = PCA(n_components=n_components)
    X_red_sk = pca_sk.fit_transform(X_scaled)
    print(f"   sklearn 解释方差比: {pca_sk.explained_variance_ratio_}")
    print(f"   结果一致: {np.allclose(np.abs(comps), np.abs(pca_sk.components_), atol=1e-4)}")

    print(f"\n2. PCA 重建与信息损失")
    for k in [1, 2, 3, 4, 5]:
        _, _, ratio_k, X_rec_k, _ = pca_fromscratch(X_scaled, k)
        reconstruction_error = np.linalg.norm(X_scaled - X_rec_k) / np.linalg.norm(X_scaled)
        print(f"   k={k}: 解释方差={ratio_k.sum():.4f}, 相对重建误差={reconstruction_error:.4f}")

    print(f"\n3. PCA 必须先标准化")
    X_raw = rng.standard_normal((100, 3))
    X_raw[:, 0] *= 100
    X_raw[:, 1] *= 10
    X_raw_scaled = StandardScaler().fit_transform(X_raw)

    pca_raw = PCA().fit(X_raw)
    pca_scaled = PCA().fit(X_raw_scaled)
    print(f"   未标准化 - 解释方差比: {pca_raw.explained_variance_ratio_[:3]}")
    print(f"   已标准化 - 解释方差比: {pca_scaled.explained_variance_ratio_[:3]}")
    print(f"   未标准化时大量级特征主导主成分!")

    print(f"\n4. PCA 用于特征压缩")
    from sklearn.datasets import load_iris
    iris = load_iris()
    X_iris = iris.data
    y_iris = iris.target

    scaler_iris = StandardScaler()
    X_iris_scaled = scaler_iris.fit_transform(X_iris)

    pca_2d = PCA(n_components=2)
    X_iris_2d = pca_2d.fit_transform(X_iris_scaled)
    print(f"   Iris 数据集 (4维 → 2维)")
    print(f"   解释方差比: {pca_2d.explained_variance_ratio_}")
    print(f"   累计: {sum(pca_2d.explained_variance_ratio_):.4f}")

    print(f"\n5. PCA 小结")
    print(f"   - PCA 找方差最大方向, 本质是 SVD")
    print(f"   - 必须先标准化 (或中心化)")
    print(f"   - 用解释方差比选维度 (常取累计 95%)")
    print(f"   - 线性降维, 非线性结构需 t-SNE/UMAP/自编码器")


if __name__ == "__main__":
    test_pca()