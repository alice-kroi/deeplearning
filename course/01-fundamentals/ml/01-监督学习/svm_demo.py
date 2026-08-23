import numpy as np
from sklearn.svm import SVC
from sklearn.datasets import make_classification
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score


def test_svm():
    print("=" * 50)
    print("支持向量机 (SVM) 演示")
    print("=" * 50)

    X, y = make_classification(
        n_samples=300, n_features=2, n_informative=2,
        n_redundant=0, n_repeated=0,
        class_sep=1.5, random_state=42
    )

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X_scaled, y, test_size=0.3, stratify=y, random_state=42
    )

    print(f"\n数据集: 2特征二分类, {len(X_tr)} 训练, {len(X_te)} 测试")
    print(f"  类别分布: 训练 {np.bincount(y_tr)}, 测试 {np.bincount(y_te)}")

    print(f"\n1. 不同核函数对比")
    for kernel in ["linear", "poly", "rbf"]:
        svm = SVC(kernel=kernel, C=1.0, random_state=42)
        svm.fit(X_tr, y_tr)
        y_pred = svm.predict(X_te)
        acc = accuracy_score(y_te, y_pred)
        n_sv = len(svm.support_vectors_)
        print(f"   {kernel:>8} 核: 准确率={acc:.4f}, 支持向量数={n_sv}")

    print(f"\n2. 正则化参数 C 的影响")
    for C in [0.01, 0.1, 1.0, 10.0, 100.0]:
        svm = SVC(kernel='rbf', C=C, random_state=42)
        svm.fit(X_tr, y_tr)
        y_pred = svm.predict(X_te)
        acc = accuracy_score(y_te, y_pred)
        print(f"   C={C:>6}: 准确率={acc:.4f}, 支持向量数={len(svm.support_vectors_)}")

    print(f"\n3. RBF 核的 γ 参数")
    for gamma in [0.01, 0.1, 1.0, 10.0]:
        svm = SVC(kernel='rbf', C=1.0, gamma=gamma, random_state=42)
        svm.fit(X_tr, y_tr)
        y_pred = svm.predict(X_te)
        acc = accuracy_score(y_te, y_pred)
        print(f"   γ={gamma:>5}: 准确率={acc:.4f}")

    print(f"\n4. SVM 的关键概念")
    print(f"   - 线性可分: 直接找最大间隔超平面")
    print(f"   - 核技巧: 隐式映射到高维, 处理非线性")
    print(f"   - C 大: 对误分类容忍度低 (可能过拟合)")
    print(f"   - C 小: 间隔大, 更平滑 (可能欠拟合)")
    print(f"   - 支持向量: 决定分类边界的关键样本")


if __name__ == "__main__":
    test_svm()