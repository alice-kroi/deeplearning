import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split


def test_trees():
    print("=" * 50)
    print("决策树与随机森林演示")
    print("=" * 50)

    X, y = make_classification(
        n_samples=300, n_features=5, n_informative=3,
        n_redundant=1, random_state=42
    )

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=42
    )

    print(f"\n数据集: 5特征二分类")

    print(f"\n1. 决策树 - 深度对过拟合的影响")
    for depth in [1, 3, 5, 10, None]:
        tree = DecisionTreeClassifier(max_depth=depth, random_state=42)
        tree.fit(X_tr, y_tr)
        train_acc = tree.score(X_tr, y_tr)
        test_acc = tree.score(X_te, y_te)
        n_leaves = tree.get_n_leaves()
        depth_str = str(depth) if depth is not None else "∞"
        print(f"   max_depth={depth_str:>4}: 训练={train_acc:.4f}, "
              f"测试={test_acc:.4f}, 叶节点数={n_leaves}")

    print(f"\n   观察: 深度越大, 训练准确率越高, 但测试准确率可能下降")
    print(f"   这就是过拟合现象!")

    print(f"\n2. 决策树特征重要性")
    tree = DecisionTreeClassifier(max_depth=3, random_state=42)
    tree.fit(X_tr, y_tr)
    importances = tree.feature_importances_
    print(f"   特征重要性: {importances}")
    print(f"   最重要特征: 第{np.argmax(importances)}号特征")

    print(f"\n3. 随机森林 - 集成学习")
    for n_estimators in [10, 50, 100, 200]:
        rf = RandomForestClassifier(
            n_estimators=n_estimators, max_depth=5,
            random_state=42, n_jobs=-1
        )
        rf.fit(X_tr, y_tr)
        train_acc = rf.score(X_tr, y_tr)
        test_acc = rf.score(X_te, y_te)
        print(f"   森林大小={n_estimators:>3}: 训练={train_acc:.4f}, 测试={test_acc:.4f}")

    print(f"\n4. 随机森林 vs 单棵决策树")
    tree = DecisionTreeClassifier(max_depth=5, random_state=42)
    tree.fit(X_tr, y_tr)
    rf = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
    rf.fit(X_tr, y_tr)
    print(f"   单棵树测试准确率: {tree.score(X_te, y_te):.4f}")
    print(f"   随机森林测试准确率: {rf.score(X_te, y_te):.4f}")
    print(f"   集成学习通常比单模型更稳健")

    print(f"\n5. 控制过拟合的超参数")
    print(f"   - max_depth: 限制树的最大深度")
    print(f"   - min_samples_split: 分裂所需最小样本数")
    print(f"   - min_samples_leaf: 叶节点最小样本数")
    print(f"   - max_features: 每个节点考虑的最大特征数")


if __name__ == "__main__":
    test_trees()