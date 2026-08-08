# -*- coding: utf-8 -*-
"""
无监督学习 —— 配套代码
课程：ml/02-无监督学习
说明：演示 K-Means 聚类与 PCA 降维，并手写实现以加深理解。
运行：python 02-无监督学习.py
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")   # 非交互后端，避免弹窗；如需查看图可改为默认后端
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.datasets import make_blobs, load_digits
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

# 尝试设置中文字体，避免中文标签显示为方块（Windows 优先用微软雅黑/黑体）
for _font in ["Microsoft YaHei", "SimHei", "DejaVu Sans"]:
    try:
        matplotlib.rcParams["font.sans-serif"] = [_font] + matplotlib.rcParams["font.sans-serif"]
        break
    except Exception:
        continue
matplotlib.rcParams["axes.unicode_minus"] = False   # 负号正常显示

# 图片保存目录（与本脚本同目录）
IMG_DIR = os.path.dirname(os.path.abspath(__file__))


def section(title: str) -> None:
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)


rng = np.random.default_rng(42)

# ============================================================
# 1. 生成数据 & 数据预处理
# ============================================================
section("1. 生成聚类数据")

X_blobs, y_true = make_blobs(
    n_samples=300, centers=3, cluster_std=1.2, random_state=42)
print(f"  数据形状: X={X_blobs.shape}")
print(f"  真实簇标签分布: {np.bincount(y_true)}")
print(f"  注意：无监督学习中 y_true 通常未知，这里仅用于事后验证")
print(f"  前 5 个样本:\n{X_blobs[:5]}")

# 标准化（K-Means 和 PCA 对尺度敏感）
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_blobs)
print(f"\n  标准化后均值≈0: {X_scaled.mean(axis=0).round(4)}")
print(f"  标准化后标准差≈1: {X_scaled.std(axis=0).round(4)}")

# ============================================================
# 2. K-Means：手写实现
# ============================================================
section("2. K-Means 手写实现")


def kmeans(X, k, max_iter=100, tol=1e-4, seed=0):
    """从零实现 K-Means 聚类。

    算法步骤:
      1. 随机选 k 个点作为初始簇心
      2. 每个样本分配到最近的簇心
      3. 更新簇心为簇内均值
      4. 重复 2-3 直到簇心不再显著变化
    """
    rng_local = np.random.default_rng(seed)
    # 随机选 k 个样本作为初始簇心
    idx = rng_local.choice(len(X), size=k, replace=False)
    centroids = X[idx].copy()

    history = [centroids.copy()]
    for it in range(max_iter):
        # 步骤 2: 分配样本到最近簇心 (欧氏距离)
        # 距离矩阵 (n_samples, k)
        dists = np.linalg.norm(X[:, None, :] - centroids[None, :, :], axis=2)
        labels = dists.argmin(axis=1)

        # 步骤 3: 更新簇心为簇内均值
        new_centroids = np.array([X[labels == j].mean(axis=0)
                                  if np.any(labels == j) else centroids[j]
                                  for j in range(k)])

        # 步骤 4: 收敛判定
        shift = np.linalg.norm(new_centroids - centroids)
        centroids = new_centroids
        history.append(centroids.copy())
        if shift < tol:
            print(f"  在第 {it + 1} 次迭代收敛 (簇心移动 {shift:.2e})")
            break

    # 计算 inertia (簇内平方和)
    inertia = np.sum((X - centroids[labels]) ** 2)
    return labels, centroids, inertia, history


labels_manual, centroids_manual, inertia_manual, hist = kmeans(X_scaled, k=3, seed=42)
print(f"  手写 K-Means 结果:")
print(f"  簇心 =\n{centroids_manual}")
print(f"  簇大小 = {np.bincount(labels_manual)}")
print(f"  Inertia (簇内平方和) = {inertia_manual:.4f}")

# ============================================================
# 3. K-Means：sklearn 实现
# ============================================================
section("3. K-Means sklearn 实现")

km = KMeans(n_clusters=3, random_state=42, n_init=10)
labels_sk = km.fit_predict(X_scaled)

print(f"  sklearn 簇心 =\n{km.cluster_centers_}")
print(f"  sklearn Inertia = {km.inertia_:.4f}")
print(f"  sklearn 标签与手写一致? {np.array_equal(labels_sk, labels_manual)}"
      f"  (可能因标签编号不同，需对齐)")

# 标签对齐后比较（簇编号可能不同）
def align_labels(true_labels, pred_labels, k):
    """把预测标签对齐到真实标签（贪心匹配）。"""
    from scipy.optimize import linear_sum_assignment
    cm = np.zeros((k, k), dtype=int)
    for t, p in zip(true_labels, pred_labels):
        cm[t, p] += 1
    # 最大化匹配 → 取负 → 最小化
    row_ind, col_ind = linear_sum_assignment(-cm)
    mapping = {col_ind[r]: row_ind[r] for r in range(len(row_ind))}
    return np.array([mapping.get(p, p) for p in pred_labels])


labels_aligned = align_labels(y_true, labels_sk, 3)
accuracy = np.mean(labels_aligned == y_true)
print(f"\n  与真实标签对齐后的准确率 = {accuracy:.4f}")

# 轮廓系数：衡量聚类质量（不依赖真实标签），范围 [-1, 1]
sil = silhouette_score(X_scaled, labels_sk)
print(f"  轮廓系数 (silhouette) = {sil:.4f}  (越接近 1 越好)")

# ============================================================
# 4. 选择 K：肘部法则与轮廓系数
# ============================================================
section("4. 选择 K：肘部法则与轮廓系数")

print("  尝试不同 K 值:")
print(f"  {'K':<5}{'Inertia':<15}{'轮廓系数':<12}")
inertias, silhouettes = [], []
K_range = range(2, 8)
for k in K_range:
    km_k = KMeans(n_clusters=k, random_state=42, n_init=10).fit(X_scaled)
    inertias.append(km_k.inertia_)
    silhouettes.append(silhouette_score(X_scaled, km_k.labels_))
    print(f"  {k:<5}{km_k.inertia_:<15.4f}{silhouettes[-1]:<12.4f}")

print("\n  → Inertia 随 K 单调下降，找'肘部'（下降骤缓处）→ 通常 K=3")
print("  → 轮廓系数最大处对应的 K 也是好选择")

# 画肘部图（保存到文件，不弹窗）
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].plot(list(K_range), inertias, "o-")
axes[0].set_xlabel("K")
axes[0].set_ylabel("Inertia")
axes[0].set_title("肘部法则 (Elbow Method)")
axes[0].axvline(3, color="r", linestyle="--", label="肘部 K=3")
axes[0].legend()

axes[1].plot(list(K_range), silhouettes, "s-", color="green")
axes[1].set_xlabel("K")
axes[1].set_ylabel("Silhouette Score")
axes[1].set_title("轮廓系数法")
axes[1].axvline(3, color="r", linestyle="--", label="最佳 K=3")
axes[1].legend()

plt.tight_layout()
plt.savefig(os.path.join(IMG_DIR, "kmeans_elbow.png"), dpi=80)
print("  肘部图已保存为 kmeans_elbow.png (脚本同目录)")

# ============================================================
# 5. K-Means 的局限：非球形簇
# ============================================================
section("5. K-Means 的局限：非球形簇")

# 生成同心圆数据（K-Means 处理不了）
angles = rng.uniform(0, 2 * np.pi, 200)
r_inner = np.ones(100) * 2.0 + rng.normal(0, 0.1, 100)
r_outer = np.ones(100) * 5.0 + rng.normal(0, 0.1, 100)
X_circle = np.vstack([
    np.column_stack([r_inner * np.cos(angles[:100]), r_inner * np.sin(angles[:100])]),
    np.column_stack([r_outer * np.cos(angles[100:]), r_outer * np.sin(angles[100:])]),
])

km_circle = KMeans(n_clusters=2, random_state=42, n_init=10).fit(X_circle)
sil_circle = silhouette_score(X_circle, km_circle.labels_)
print(f"  同心圆数据: K-Means 轮廓系数 = {sil_circle:.4f}  (效果差)")
print("  → K-Means 假设簇为凸球形，对环形/月牙形簇失败")
print("  → 应改用 DBSCAN / 谱聚类等基于密度的方法")

# ============================================================
# 6. PCA：手写实现（基于 SVD）
# ============================================================
section("6. PCA 手写实现")


def pca_manual(X, n_components):
    """基于 SVD 的 PCA 实现。

    步骤:
      1. 中心化（减均值）
      2. 对中心化数据做 SVD: X_c = U Σ V^T
      3. 主成分 = V 的前 n_components 列
      4. 降维结果 = X_c @ V[:, :n_components]
    """
    mean = X.mean(axis=0)
    X_centered = X - mean
    # SVD
    U, S, Vt = np.linalg.svd(X_centered, full_matrices=False)
    # 主成分（每行一个方向）
    components = Vt[:n_components]
    # 解释方差比 =奇异值平方 / 总和
    explained_ratio = (S ** 2) / np.sum(S ** 2)
    # 降维
    X_reduced = X_centered @ components.T
    return X_reduced, components, explained_ratio[:n_components]


X_pca_manual, comps_manual, ratio_manual = pca_manual(X_scaled, n_components=2)
print(f"  手写 PCA:")
print(f"  主成分 (每行一个方向) =\n{comps_manual}")
print(f"  解释方差比 = {ratio_manual}")
print(f"  累计解释方差 = {ratio_manual.sum():.4f}")
print(f"  降维后形状 = {X_pca_manual.shape}")

# ============================================================
# 7. PCA：sklearn 实现
# ============================================================
section("7. PCA sklearn 实现")

pca = PCA(n_components=2)
X_pca_sk = pca.fit_transform(X_scaled)

print(f"  sklearn PCA:")
print(f"  主成分 =\n{pca.components_}")
print(f"  解释方差比 = {pca.explained_variance_ratio_}")
print(f"  累计解释方差 = {pca.explained_variance_ratio_.sum():.4f}")
print(f"  与手写结果一致? "
      f"主成分: {np.allclose(np.abs(pca.components_), np.abs(comps_manual), atol=1e-6)}"
      f"  (符号可能不同，PCA 方向有正负歧义)")
print(f"  降维结果一致? {np.allclose(np.abs(X_pca_sk), np.abs(X_pca_manual), atol=1e-6)}")

# ============================================================
# 8. PCA 实战：手写数字降维与可视化
# ============================================================
section("8. PCA 实战：手写数字降维")

digits = load_digits()
X_digits, y_digits = digits.data, digits.target
print(f"  手写数字数据集: X={X_digits.shape}, 类别={np.unique(y_digits)}")
print(f"  原始维度: {X_digits.shape[1]} (8x8 像素展平)")

# 标准化
X_digits_scaled = StandardScaler().fit_transform(X_digits)

# 降到 2 维可视化
pca_digits = PCA(n_components=2)
X_digits_2d = pca_digits.fit_transform(X_digits_scaled)

print(f"\n  PCA 降到 2 维:")
print(f"  解释方差比 = {pca_digits.explained_variance_ratio_.round(4)}")
print(f"  累计解释方差 = {pca_digits.explained_variance_ratio_.sum():.4f}")
print(f"  → 仅 2 维就保留了约 22% 方差，能大致区分数字")

# 各主成分的"含义"：可视化主成分图像
print(f"\n  第一主成分对应的'图像'（前 16 像素值）:")
print(f"  {pca_digits.components_[0][:16].round(3)}")

# 评估降维后用 K-Means 聚类的效果
km_digits = KMeans(n_clusters=10, random_state=42, n_init=10).fit(X_digits_2d)
labels_d = align_labels(y_digits, km_digits.labels_, 10)
print(f"\n  PCA(2D) + KMeans(k=10) 的聚类准确率 = {np.mean(labels_d == y_digits):.4f}")
print("  → 无监督聚类在 2D 上达不到高准确率，但能发现数据结构")

# ============================================================
# 9. 降维维度选择：累计方差贡献率
# ============================================================
section("9. 选择 PCA 维度")

pca_full = PCA().fit(X_digits_scaled)
cum_var = np.cumsum(pca_full.explained_variance_ratio_)

# 找到累计方差达到 90% / 95% / 99% 所需维度
for target in [0.80, 0.90, 0.95, 0.99]:
    n_needed = np.argmax(cum_var >= target) + 1
    print(f"  保留 {target:.0%} 方差需要 {n_needed} 维 (原始 {X_digits.shape[1]} 维)")

# 画累计方差曲线
fig2, ax = plt.subplots(figsize=(8, 4))
ax.plot(np.arange(1, len(cum_var) + 1), cum_var, "o-", markersize=3)
ax.axhline(0.95, color="r", linestyle="--", label="95% 方差")
ax.set_xlabel("主成分数量")
ax.set_ylabel("累计解释方差比")
ax.set_title("PCA 累计方差贡献率（手写数字数据集）")
ax.legend()
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(IMG_DIR, "pca_variance.png"), dpi=80)
print("\n  累计方差曲线已保存为 pca_variance.png (脚本同目录)")

# ============================================================
# 10. PCA 重建：信息损失可视化
# ============================================================
section("10. PCA 重建与信息损失")

# 用不同维度重建一个数字图像
n_comps_list = [1, 5, 10, 20, 40]
fig3, axes = plt.subplots(2, len(n_comps_list) + 1, figsize=(12, 4))
sample_idx = 0
original = X_digits_scaled[sample_idx].reshape(8, 8)

# 第一行第一格：原图
axes[0, 0].imshow(original, cmap="gray")
axes[0, 0].set_title("原始(64维)")
axes[0, 0].axis("off")
# 第一行其余格：各维度重建
for col, n_comp in enumerate(n_comps_list, start=1):
    pca_recon = PCA(n_components=n_comp).fit(X_digits_scaled)
    projected = pca_recon.transform(X_digits_scaled[sample_idx:sample_idx + 1])
    reconstructed = pca_recon.inverse_transform(projected).reshape(8, 8)
    axes[0, col].imshow(reconstructed, cmap="gray")
    axes[0, col].set_title(f"{n_comp}维重建")
    axes[0, col].axis("off")

# 第二行：展示各维度下的整体重建 MSE
axes[1, 0].text(0.5, 0.5, "重建\nMSE:", ha="center", va="center", fontsize=11)
axes[1, 0].axis("off")
for col, n_comp in enumerate(n_comps_list, start=1):
    pca_r = PCA(n_components=n_comp).fit(X_digits_scaled)
    proj = pca_r.transform(X_digits_scaled)
    recon = pca_r.inverse_transform(proj)
    err = np.mean((X_digits_scaled - recon) ** 2)
    axes[1, col].text(0.5, 0.5, f"{err:.3f}",
                      ha="center", va="center", fontsize=11)
    axes[1, col].set_title(f"{n_comp}维")
    axes[1, col].axis("off")

plt.suptitle("PCA 重建：维度越多，越接近原图")
plt.tight_layout()
plt.savefig(os.path.join(IMG_DIR, "pca_reconstruction.png"), dpi=80)
print("  重建对比图已保存为 pca_reconstruction.png (脚本同目录)")
print("  → 维度越多重建越清晰，但信息增益递减")

print("\n运行完毕 ✅")
