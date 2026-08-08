# -*- coding: utf-8 -*-
"""
概率与统计 —— 配套代码
课程：math/03-概率与统计
说明：演示常见概率分布、贝叶斯公式、最大似然估计、期望方差与信息熵。
运行：python 03-概率与统计.py
"""

import math
import numpy as np

np.set_printoptions(precision=4, suppress=True)


def section(title: str) -> None:
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)


rng = np.random.default_rng(42)

# ============================================================
# 1. 常见概率分布
# ============================================================
section("1. 常见概率分布")

# 1.1 伯努利分布: 单次试验，p 为成功概率
p = 0.3
samples_bern = rng.binomial(n=1, p=p, size=10000)
print(f"伯努利分布 (p={p})")
print(f"  样本均值（应接近 p）: {samples_bern.mean():.4f}")
print(f"  样本方差（应接近 p(1-p)={p * (1 - p):.4f}）: {samples_bern.var():.4f}")

# 1.2 二项分布: n 次伯努利试验成功次数
n, p = 10, 0.5
samples_binom = rng.binomial(n=n, p=p, size=10000)
print(f"\n二项分布 (n={n}, p={p})")
print(f"  理论均值 E[X]=np={n * p}, 样本均值: {samples_binom.mean():.4f}")
print(f"  理论方差 Var=np(1-p)={n * p * (1 - p):.4f}, 样本方差: {samples_binom.var():.4f}")
print(f"  取值分布（0~10 的频率）:")
for k in range(n + 1):
    print(f"    P(X={k}) 理论={math.comb(n, k) * p ** k * (1 - p) ** (n - k):.4f}"
          f"  经验={np.mean(samples_binom == k):.4f}")

# 1.3 正态分布: 均值 μ、标准差 σ
mu, sigma = 0.0, 1.0
samples_norm = rng.normal(loc=mu, scale=sigma, size=100000)
print(f"\n正态分布 (μ={mu}, σ={sigma})")
print(f"  样本均值: {samples_norm.mean():.4f}, 样本标准差: {samples_norm.std():.4f}")
print(f"  P(|X-μ|<σ)≈0.6827, 经验值: {np.mean(np.abs(samples_norm - mu) < sigma):.4f}")
print(f"  P(|X-μ|<2σ)≈0.9545, 经验值: {np.mean(np.abs(samples_norm - mu) < 2 * sigma):.4f}")

# 1.4 均匀分布
samples_unif = rng.uniform(low=0, high=1, size=100000)
print(f"\n均匀分布 U(0,1)")
print(f"  样本均值（应为 0.5）: {samples_unif.mean():.4f}")
print(f"  样本方差（应为 1/12≈0.0833）: {samples_unif.var():.4f}")

# ============================================================
# 2. 期望、方差、协方差
# ============================================================
section("2. 期望、方差与协方差")

# 生成二维数据，观察协方差
x = rng.normal(0, 1, 5000)
y = 2 * x + rng.normal(0, 0.5, 5000)   # y 与 x 强相关
data = np.stack([x, y], axis=1)

print("二维数据 (x, y=2x+噪声):")
print(f"  E[X]   = {data[:, 0].mean():.4f}")
print(f"  E[Y]   = {data[:, 1].mean():.4f}")
print(f"  Var[X] = {data[:, 0].var():.4f}")
print(f"  Var[Y] = {data[:, 1].var():.4f}")
print(f"  Cov[X,Y] = {np.cov(data, rowvar=False)[0, 1]:.4f}")
print(f"  相关系数 ρ = {np.corrcoef(data, rowvar=False)[0, 1]:.4f}")

# 协方差矩阵
print(f"\n协方差矩阵:\n{np.cov(data, rowvar=False)}")

# ============================================================
# 3. 贝叶斯公式
# ============================================================
section("3. 贝叶斯公式")

# 经典医学检验示例
# 设：疾病患病率 P(D)=0.01，检测灵敏度 P(T+|D)=0.99，误诊率 P(T+|¬D)=0.05
# 求：检测阳性时真正患病的概率 P(D|T+) = ?
P_D = 0.01
P_notD = 1 - P_D
P_T_given_D = 0.99
P_T_given_notD = 0.05

# 全概率公式求 P(T+)
P_T = P_T_given_D * P_D + P_T_given_notD * P_notD
# 贝叶斯公式
P_D_given_T = (P_T_given_D * P_D) / P_T

print("医学检验示例：")
print(f"  患病率 P(D)        = {P_D}")
print(f"  灵敏度 P(T+|D)     = {P_T_given_D}")
print(f"  误诊率 P(T+|¬D)    = {P_T_given_notD}")
print(f"  全概率 P(T+)       = {P_T:.4f}")
print(f"  后验 P(D|T+)       = {P_D_given_T:.4f}")
print(f"  → 阳性结果下真正患病的概率仅 {P_D_given_T:.2%}")
print("  → 即使检测很准，先验概率低时后验仍可能不高（基础率忽视谬误）")

# ============================================================
# 4. 最大似然估计 (MLE)
# ============================================================
section("4. 最大似然估计 MLE")


def gaussian_log_likelihood(mu, sigma, data):
    """高斯分布的对数似然。"""
    n = len(data)
    return -0.5 * n * np.log(2 * np.pi * sigma ** 2) \
           - 0.5 * np.sum((data - mu) ** 2) / sigma ** 2


# 生成真实数据
true_mu, true_sigma = 3.0, 2.0
data_mle = rng.normal(true_mu, true_sigma, size=1000)

# 解析 MLE: μ_hat = mean, σ_hat = std
mu_hat = data_mle.mean()
sigma_hat = data_mle.std()
print(f"真实参数: μ={true_mu}, σ={true_sigma}")
print(f"MLE 估计: μ_hat={mu_hat:.4f}, σ_hat={sigma_hat:.4f}")

# 数值验证：在 MLE 处对数似然最大
print("\n对数似然随 μ 的变化（应在一hat处最大）:")
for mu_try in [2.5, 2.8, mu_hat, 3.2, 3.5]:
    ll = gaussian_log_likelihood(mu_try, sigma_hat, data_mle)
    marker = " ← MLE" if abs(mu_try - mu_hat) < 1e-6 else ""
    print(f"  μ={mu_try:.4f}, log-likelihood={ll:.2f}{marker}")

# 数值验证：手动用梯度上升寻找 MLE
print("\n梯度上升法求 μ 的 MLE:")
mu_est = 0.0   # 初始猜测
lr = 0.001
for step in range(200):
    # d(log L)/dμ = Σ(x_i - μ) / σ^2
    grad = np.sum(data_mle - mu_est) / sigma_hat ** 2
    mu_est += lr * grad
    if step % 50 == 0 or step == 199:
        print(f"  step {step}: μ={mu_est:.4f}, 梯度={grad:.2f}")
print(f"  → 与解析 MLE {mu_hat:.4f} 一致")

# ============================================================
# 5. 信息熵
# ============================================================
section("5. 信息熵与交叉熵")


def entropy(probs):
    """香农熵: H(p) = -Σ p_i log2 p_i  (单位: bit)"""
    probs = np.asarray(probs)
    probs = probs[probs > 0]   # 0 log 0 = 0
    return -np.sum(probs * np.log2(probs))


def cross_entropy(p, q):
    """交叉熵: H(p, q) = -Σ p_i log2 q_i"""
    p = np.asarray(p)
    q = np.asarray(q)
    mask = p > 0
    return -np.sum(p[mask] * np.log2(q[mask]))


def kl_divergence(p, q):
    """KL 散度: D_KL(p||q) = Σ p_i log2(p_i / q_i)"""
    p = np.asarray(p)
    q = np.asarray(q)
    mask = p > 0
    return np.sum(p[mask] * np.log2(p[mask] / q[mask]))


# 三种分布的熵
distributions = {
    "均匀 (最不确定)": [0.25, 0.25, 0.25, 0.25],
    "中等偏向": [0.4, 0.3, 0.2, 0.1],
    "几乎确定": [0.97, 0.01, 0.01, 0.01],
}
print("不同分布的信息熵（越不确定，熵越大）:")
for name, dist in distributions.items():
    print(f"  {name}: H = {entropy(dist):.4f} bit")

# 均匀分布熵最大（n 个等概率事件）
n_cat = 4
print(f"\n4 分类均匀分布熵 = log2(4) = {np.log2(n_cat):.4f} bit = 理论最大值")

# 交叉熵与 KL 散度
p_true = [0.7, 0.2, 0.1]
q_pred = [0.5, 0.3, 0.2]
print(f"\n真实分布 p = {p_true}")
print(f"预测分布 q = {q_pred}")
print(f"  H(p)        = {entropy(p_true):.4f}")
print(f"  H(p, q)     = {cross_entropy(p_true, q_pred):.4f}")
print(f"  D_KL(p||q)  = {kl_divergence(p_true, q_pred):.4f}")
print(f"  验证 H(p,q) = H(p) + D_KL(p||q)? "
      f"{np.isclose(cross_entropy(p_true, q_pred), entropy(p_true) + kl_divergence(p_true, q_pred))}")
print("  → 分类任务的交叉熵损失 = H(p) + KL(p||q)，最小化交叉熵等价于最小化 KL")

# ============================================================
# 6. 大数定律与中心极限定理的演示
# ============================================================
section("6. 大数定律 & 中心极限定理")

# 大数定律: 样本均值随 n 增大收敛到期望
print("大数定律：投掷均匀骰子，样本均值应趋近于 3.5")
for n in [10, 100, 1000, 10000, 100000]:
    rolls = rng.integers(1, 7, size=n)
    print(f"  n={n:<6} 样本均值 = {rolls.mean():.4f}")

# 中心极限定理: 大量独立同分布变量之和近似正态
print("\n中心极限定理：均匀分布的样本均值近似正态")
sample_means = [rng.uniform(0, 1, size=30).mean() for _ in range(10000)]
print(f"  U(0,1) 的理论均值=0.5, 方差=1/12≈0.0833")
print(f"  30 个样本均值的经验分布: 均值={np.mean(sample_means):.4f}, "
      f"标准差={np.std(sample_means):.4f}")
print(f"  理论标准差 σ/√n = {np.sqrt(1/12/30):.4f}")

print("\n运行完毕 ✅")
