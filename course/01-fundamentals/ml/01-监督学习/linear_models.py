import numpy as np
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.datasets import make_regression, make_classification
from sklearn.model_selection import train_test_split


def linear_regression_fromscratch(X, y):
    X_b = np.c_[np.ones(X.shape[0]), X]
    w = np.linalg.inv(X_b.T @ X_b) @ X_b.T @ y
    return w


def logistic_regression_sgd(X, y, lr=0.01, n_epochs=1000):
    n, d = X.shape
    w = np.zeros(d)
    b = 0.0
    for epoch in range(n_epochs):
        z = X @ w + b
        a = 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))
        dz = a - y
        dw = X.T @ dz / n
        db = dz.mean()
        w -= lr * dw
        b -= lr * db
    return w, b


def test_linear_models():
    print("=" * 50)
    print("线性模型演示")
    print("=" * 50)

    print(f"\n1. 线性回归 - 闭式解 vs sklearn")
    X, y = make_regression(n_samples=200, n_features=3, noise=10, random_state=42)

    w_closed = linear_regression_fromscratch(X, y)
    print(f"   闭式解权重: {w_closed[1:]}")
    print(f"   闭式解偏置: {w_closed[0]:.4f}")

    lin_reg = LinearRegression()
    lin_reg.fit(X, y)
    print(f"   sklearn 权重: {lin_reg.coef_}")
    print(f"   sklearn 偏置: {lin_reg.intercept_:.4f}")
    print(f"   结果一致: {np.allclose(w_closed[1:], lin_reg.coef_, atol=1e-6)}")

    y_pred_sk = lin_reg.predict(X)
    mse_sk = np.mean((y - y_pred_sk) ** 2)
    r2_sk = lin_reg.score(X, y)
    print(f"   sklearn MSE: {mse_sk:.4f}")
    print(f"   sklearn R²:  {r2_sk:.4f}")

    print(f"\n2. 岭回归 (Ridge) - 带 L2 正则化")
    ridge = Ridge(alpha=1.0)
    ridge.fit(X, y)
    print(f"   Ridge 权重: {ridge.coef_}")
    print(f"   Ridge R²:   {ridge.score(X, y):.4f}")

    print(f"\n3. 逻辑回归 - 二分类")
    X_cls, y_cls = make_classification(
        n_samples=200, n_features=4, n_informative=3,
        n_redundant=0, random_state=42
    )

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_cls)

    X_tr, X_te, y_tr, y_te = train_test_split(
        X_scaled, y_cls, test_size=0.2, stratify=y_cls, random_state=42
    )

    log_reg = LogisticRegression(max_iter=1000)
    log_reg.fit(X_tr, y_tr)
    print(f"   sklearn 逻辑回归系数: {log_reg.coef_[0]}")
    print(f"   sklearn 准确率: {log_reg.score(X_te, y_te):.4f}")

    w_sgd, b_sgd = logistic_regression_sgd(X_tr, y_tr, lr=0.1, n_epochs=2000)
    y_pred_sgd = (X_te @ w_sgd + b_sgd > 0).astype(int)
    acc_sgd = np.mean(y_pred_sgd == y_te)
    print(f"   手写 SGD 准确率: {acc_sgd:.4f}")

    print(f"\n4. 预测概率与阈值调整")
    y_proba = log_reg.predict_proba(X_te)
    print(f"   前5个样本的预测概率:")
    for i in range(5):
        print(f"     样本{i}: P(正类)={y_proba[i, 1]:.4f}, 实际={y_te[i]}")

    for thr in [0.3, 0.5, 0.7]:
        y_pred_thr = (y_proba[:, 1] >= thr).astype(int)
        prec = np.mean(y_pred_thr[y_te == 1] == 1) if np.sum(y_pred_thr == 1) > 0 else 0
        rec = np.mean(y_pred_thr[y_pred_thr == 1] == y_te[y_pred_thr == 1]) if np.sum(y_pred_thr == 1) > 0 else 0
        print(f"   阈值={thr}: 预测正类比例={np.mean(y_pred_thr):.2f}")


if __name__ == "__main__":
    test_linear_models()