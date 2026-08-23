import numpy as np


def gaussian_log_likelihood(mu, sigma, data):
    data = np.asarray(data)
    n = len(data)
    return -0.5 * n * np.log(2 * np.pi * sigma ** 2) \
           - 0.5 * np.sum((data - mu) ** 2) / sigma ** 2


def gaussian_mle(data):
    data = np.asarray(data)
    mu_hat = np.mean(data)
    sigma_hat = np.std(data, ddof=0)
    return mu_hat, sigma_hat


def exponential_log_likelihood(lam, data):
    data = np.asarray(data)
    n = len(data)
    if lam <= 0:
        return -np.inf
    log_data = np.sum(np.log(data[data > 0]))
    return n * np.log(lam) - lam * np.sum(data)


def exponential_mle(data):
    data = np.asarray(data)
    x_bar = np.mean(data)
    lam_hat = 1.0 / x_bar
    return lam_hat


def mle_optimization_demo():
    print("=" * 50)
    print("最大似然估计 (MLE) 演示")
    print("=" * 50)

    rng = np.random.default_rng(42)
    true_mu, true_sigma = 5.0, 2.0
    data = rng.normal(true_mu, true_sigma, size=500)

    print(f"\n1. 高斯分布 MLE")
    print(f"   真值: μ={true_mu}, σ={true_sigma}")
    mu_hat, sigma_hat = gaussian_mle(data)
    print(f"   MLE:  μ̂={mu_hat:.4f}, σ̂={sigma_hat:.4f}")

    mu_vals = np.linspace(3, 7, 200)
    sigma_fixed = true_sigma
    ll_vals = [gaussian_log_likelihood(m, sigma_fixed, data) for m in mu_vals]
    best_mu = mu_vals[np.argmax(ll_vals)]
    print(f"   对数似然最大化 μ: {best_mu:.4f}")

    print(f"\n2. MLE 闭式解验证")
    print(f"   高斯分布 MLE 的解析解就是样本均值和样本标准差")
    print(f"   这与我们直觉一致: 用样本均值估计总体均值")

    print(f"\n3. 指数分布 MLE")
    true_lam = 1.5
    data_exp = rng.exponential(1.0 / true_lam, size=500)
    lam_hat = exponential_mle(data_exp)
    print(f"   真值: λ={true_lam}")
    print(f"   MLE:  λ̂=1/x̄ = {lam_hat:.4f}")

    print(f"\n4. 数值最大化 vs 解析 MLE")
    from scipy.optimize import minimize_scalar

    def neg_ll(mu):
        return -gaussian_log_likelihood(mu, sigma_hat, data)

    result = minimize_scalar(neg_ll, bounds=(3, 7), method='bounded')
    print(f"   数值优化 MLE: μ̂={result.x:.4f}")
    print(f"   解析 MLE:     μ̂={mu_hat:.4f}")
    print(f"   两者一致: {np.allclose(result.x, mu_hat, atol=1e-4)}")

    print(f"\n5. MLE 与正则化 (MAP)")
    print(f"   MLE: 不引入先验, 纯数据驱动")
    print(f"   MAP: 在 MLE 上加先验, 等价于正则化")
    print(f"   小样本下 MAP 更稳")


if __name__ == "__main__":
    mle_optimization_demo()