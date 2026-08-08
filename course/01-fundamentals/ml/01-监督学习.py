# -*- coding: utf-8 -*-
"""
监督学习 —— 配套代码
课程：ml/01-监督学习
说明：用 scikit-learn 演示线性回归、逻辑回归、SVM、决策树，并计算评估指标。
运行：python 01-监督学习.py
"""

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification, make_regression, load_breast_cancer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    mean_squared_error, r2_score,
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report,
)


def section(title: str) -> None:
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)


rng = np.random.default_rng(42)

# ============================================================
# 1. 线性回归：从手写解析解到 sklearn
# ============================================================
section("1. 线性回归")

# 生成回归数据：y = 3x1 + 1.5x2 - 2 + 噪声
X, y = make_regression(n_samples=200, n_features=2, noise=15,
                       bias=-2, random_state=42)
y_true_coef = 3.0  # 真实关系会被 make_regression 内部缩放，这里仅示意
print(f"  数据形状: X={X.shape}, y={y.shape}")

# 1.1 手写闭式解: w = (X^T X)^{-1} X^T y
X_b = np.c_[np.ones(X.shape[0]), X]   # 加偏置列
w_closed = np.linalg.inv(X_b.T @ X_b) @ X_b.T @ y
print(f"  闭式解权重 [b, w1, w2] = {w_closed}")

# 1.2 sklearn 实现
lin_reg = LinearRegression()
lin_reg.fit(X, y)
print(f"  sklearn 截距 = {lin_reg.intercept_:.4f}")
print(f"  sklearn 系数 = {lin_reg.coef_}")
print(f"  R^2 训练集 = {lin_reg.score(X, y):.4f}")

# 1.3 预测与评估
y_pred = lin_reg.predict(X)
print(f"  MSE = {mean_squared_error(y, y_pred):.4f}")
print(f"  R² = {r2_score(y, y_pred):.4f}")
print("  → R² 越接近 1 越好；MSE 是预测值与真实值平方误差的均值")

# ============================================================
# 2. 逻辑回归：二分类
# ============================================================
section("2. 逻辑回归（二分类）")

# 使用乳腺癌数据集（标准二分类）
cancer = load_breast_cancer()
X_c, y_c = cancer.data, cancer.target
print(f"  乳腺癌数据集: X={X_c.shape}, 类别分布={np.bincount(y_c)}")
print(f"  特征数: {X_c.shape[1]}，类别 0=恶性, 1=良性")

# 标准化（逻辑回归对尺度敏感，特别是 L1/L2 正则）
scaler = StandardScaler()
X_c_scaled = scaler.fit_transform(X_c)

# 切分训练/测试集
X_train, X_test, y_train, y_test = train_test_split(
    X_c_scaled, y_c, test_size=0.2, random_state=42, stratify=y_c)
print(f"  训练集: {X_train.shape[0]} 样本, 测试集: {X_test.shape[0]} 样本")

# 训练逻辑回归
log_reg = LogisticRegression(max_iter=1000, random_state=42)
log_reg.fit(X_train, y_train)

# 预测概率与类别
y_proba = log_reg.predict_proba(X_test)[:, 1]   # 正类概率
y_pred_c = log_reg.predict(X_test)

print(f"\n  前 5 个样本预测概率: {y_proba[:5].round(3)}")
print(f"  前 5 个预测类别    : {y_pred_c[:5]}")
print(f"  前 5 个真实类别    : {y_test[:5]}")

# 评估指标
acc = accuracy_score(y_test, y_pred_c)
prec = precision_score(y_test, y_pred_c)
rec = recall_score(y_test, y_pred_c)
f1 = f1_score(y_test, y_pred_c)
print(f"\n  准确率 Accuracy  = {acc:.4f}")
print(f"  精确率 Precision = {prec:.4f}  (预测为良性的，有多少真是良性)")
print(f"  召回率 Recall    = {rec:.4f}  (真实良性中，有多少被预测出来)")
print(f"  F1 分数          = {f1:.4f}  (精确率与召回率的调和平均)")
print(f"\n  混淆矩阵:\n{confusion_matrix(y_test, y_pred_c)}")

# ============================================================
# 3. 支持向量机 (SVM)
# ============================================================
section("3. 支持向量机 SVM")

# 用同一个乳腺癌数据集，对比不同核函数
print("  对比不同核函数的 SVM:")
for kernel in ["linear", "poly", "rbf"]:
    svm = SVC(kernel=kernel, C=1.0, random_state=42)
    svm.fit(X_train, y_train)
    y_pred_svm = svm.predict(X_test)
    print(f"    kernel={kernel:7s} → 准确率={accuracy_score(y_test, y_pred_svm):.4f}, "
          f"F1={f1_score(y_test, y_pred_svm):.4f}")

# C 参数的影响：C 大 = 对误分类容忍度低（可能过拟合）
print("\n  正则参数 C 对 RBF 核的影响:")
for C in [0.01, 1.0, 100.0]:
    svm = SVC(kernel="rbf", C=C, random_state=42)
    svm.fit(X_train, y_train)
    train_acc = accuracy_score(y_train, svm.predict(X_train))
    test_acc = accuracy_score(y_test, svm.predict(X_test))
    print(f"    C={C:<7} → 训练集={train_acc:.4f}, 测试集={test_acc:.4f}"
          f"  {'(可能过拟合)' if train_acc - test_acc > 0.03 else ''}")

# ============================================================
# 4. 决策树
# ============================================================
section("4. 决策树")

# 训练决策树
tree = DecisionTreeClassifier(max_depth=3, random_state=42)
tree.fit(X_train, y_train)
y_pred_tree = tree.predict(X_test)

print(f"  树深度: {tree.get_depth()}, 叶节点数: {tree.get_n_leaves()}")
print(f"  准确率 = {accuracy_score(y_test, y_pred_tree):.4f}")
print(f"  F1     = {f1_score(y_test, y_pred_tree):.4f}")

# 特征重要性（决策树能自动给特征排序）
importances = pd.Series(tree.feature_importances_, index=cancer.feature_names)
print(f"\n  Top 5 重要特征:")
print(importances.nlargest(5).sort_values(ascending=True).map("{:.4f}".format))

# 深度对过拟合的影响
print("\n  树深度对训练/测试准确率的影响（观察过拟合）:")
for depth in [1, 3, 5, 10, None]:
    t = DecisionTreeClassifier(max_depth=depth, random_state=42)
    t.fit(X_train, y_train)
    tr = accuracy_score(y_train, t.predict(X_train))
    te = accuracy_score(y_test, t.predict(X_test))
    name = str(depth) if depth else "无限制"
    gap = tr - te
    flag = " ← 过拟合" if gap > 0.05 else ""
    print(f"    depth={name:5s} → 训练={tr:.4f}, 测试={te:.4f}, gap={gap:.4f}{flag}")

# ============================================================
# 5. 模型对比：用 classification_report 全方位评估
# ============================================================
section("5. 模型对比与详细报告")

models = {
    "逻辑回归": LogisticRegression(max_iter=1000, random_state=42),
    "SVM (RBF)": SVC(kernel="rbf", C=1.0, random_state=42),
    "决策树": DecisionTreeClassifier(max_depth=3, random_state=42),
}

results = []
for name, model in models.items():
    model.fit(X_train, y_train)
    y_p = model.predict(X_test)
    results.append({
        "模型": name,
        "准确率": accuracy_score(y_test, y_p),
        "精确率": precision_score(y_test, y_p),
        "召回率": recall_score(y_test, y_p),
        "F1": f1_score(y_test, y_p),
    })

results_df = pd.DataFrame(results).set_index("模型")
print("  三个模型在测试集上的对比:")
print(results_df.round(4))

print("\n  逻辑回归的详细分类报告:")
log_reg2 = LogisticRegression(max_iter=1000, random_state=42).fit(X_train, y_train)
print(classification_report(y_test, log_reg2.predict(X_test),
                            target_names=["恶性", "良性"]))

# ============================================================
# 6. 评估指标深入：精确率/召回率的权衡
# ============================================================
section("6. 精确率 vs 召回率权衡")

# 调整阈值观察 P/R 权衡（默认阈值 0.5）
log_reg3 = LogisticRegression(max_iter=1000, random_state=42).fit(X_train, y_train)
y_proba_test = log_reg3.predict_proba(X_test)[:, 1]

print("  调整决策阈值（恶性=0, 良性=1，预测良性概率 > 阈值 → 良性）:")
print(f"  {'阈值':<8}{'准确率':<10}{'精确率':<10}{'召回率':<10}{'F1':<10}")
for thr in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]:
    y_pred_thr = (y_proba_test >= thr).astype(int)
    print(f"  {thr:<8.2f}{accuracy_score(y_test, y_pred_thr):<10.4f}"
          f"{precision_score(y_test, y_pred_thr):<10.4f}"
          f"{recall_score(y_test, y_pred_thr):<10.4f}"
          f"{f1_score(y_test, y_pred_thr):<10.4f}")

print("\n  → 阈值越高，预测为良性越保守（精确率↑、召回率↓）")
print("  → 医疗场景中，宁可错杀不可放过，召回率更重要（少漏诊恶性）")

print("\n运行完毕 ✅")
