import numpy as np


def bernoulli_sample(p, size=1, rng=None):
    if rng is None:
        rng = np.random.default_rng()
    return rng.binomial(1, p, size=size)


def binomial_sample(n, p, size=1, rng=None):
    if rng is None:
        rng = np.random.default_rng()
    return rng.binomial(n, p, size=size)


def normal_sample(mu, sigma, size=1, rng=None):
    if rng is None:
        rng = np.random.default_rng()
    return rng.normal(mu, sigma, size=size)


def uniform_sample(low, high, size=1, rng=None):
    if rng is None:
        rng = np.random.default_rng()
    return rng.uniform(low, high, size=size)


def exponential_sample(lam, size=1, rng=None):
    if rng is None:
        rng = np.random.default_rng()
    return rng.exponential(1.0 / lam, size=size)


def compute_statistics(data):
    data = np.asarray(data)
    return {
        "均值": np.mean(data),
        "方差": np.var(data),
        "标准差": np.std(data),
        "最小值": np.min(data),
        "最大值": np.max(data),
        "中位数": np.median(data),
    }


def covariance_matrix(data):
    return np.cov(data, rowvar=False)


def correlation_matrix(data):
    return np.corrcoef(data, rowvar=False)


def test_distributions():
    print("=" * 50)
    print("常见概率分布演示")
    print("=" * 50)

    rng = np.random.default_rng(42)

    print(f"\n1. 伯努利分布 Bernoulli(p=0.3)")
    samples = bernoulli_sample(0.3, size=10000, rng=rng)
    stats = compute_statistics(samples)
    print(f"   理论均值: 0.3, 实际: {stats['均值']:.4f}")
    print(f"   理论方差: 0.21, 实际: {stats['方差']:.4f}")
    print(f"   唯一值: {np.unique(samples)}")

    print(f"\n2. 二项分布 Binomial(n=10, p=0.5)")
    samples = binomial_sample(10, 0.5, size=10000, rng=rng)
    stats = compute_statistics(samples)
    print(f"   理论均值: 5.0, 实际: {stats['均值']:.4f}")
    print(f"   理论方差: 2.5, 实际: {stats['方差']:.4f}")

    print(f"\n3. 正态分布 N(0, 1)")
    samples = normal_sample(0, 1, size=100000, rng=rng)
    stats = compute_statistics(samples)
    print(f"   理论均值: 0.0, 实际: {stats['均值']:.4f}")
    print(f"   理论方差: 1.0, 实际: {stats['方差']:.4f}")

    print(f"\n4. 均匀分布 U(0, 1)")
    samples = uniform_sample(0, 1, size=100000, rng=rng)
    stats = compute_statistics(samples)
    print(f"   理论均值: 0.5, 实际: {stats['均值']:.4f}")
    print(f"   理论方差: {1/12:.4f}, 实际: {stats['方差']:.4f}")

    print(f"\n5. 指数分布 Exp(λ=2)")
    samples = exponential_sample(2, size=100000, rng=rng)
    stats = compute_statistics(samples)
    print(f"   理论均值: 0.5, 实际: {stats['均值']:.4f}")
    print(f"   理论方差: 0.25, 实际: {stats['方差']:.4f}")

    print(f"\n6. 协方差与相关系数")
    n = 1000
    x = rng.normal(0, 1, size=n)
    y = 2 * x + rng.normal(0, 0.5, size=n)
    data = np.column_stack([x, y])
    cov = covariance_matrix(data)
    corr = correlation_matrix(data)
    print(f"   协方差矩阵:\n{cov}")
    print(f"   相关系数矩阵:\n{corr}")
    print(f"   相关系数 ≈ {corr[0,1]:.4f} (接近 2/√5 ≈ 0.894)")

    print(f"\n7. 中心极限定理演示")
    sample_means = []
    for _ in range(10000):
        sample = rng.uniform(0, 1, size=50)
        sample_means.append(np.mean(sample))
    sample_means = np.array(sample_means)
    stats = compute_statistics(sample_means)
    print(f"   从均匀分布采样 (n=50, 10000次)")
    print(f"   样本均值的均值: {stats['均值']:.4f} (理论: 0.5)")
    print(f"   样本均值的方差: {stats['方差']:.6f} (理论: 1/600 ≈ 0.001667)")


if __name__ == "__main__":
    test_distributions()