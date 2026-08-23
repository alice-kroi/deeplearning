import numpy as np
from sklearn.model_selection import cross_val_score, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import make_classification
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score


def test_evaluation():
    print("=" * 50)
    print("模型评估与选择演示")
    print("=" * 50)

    X, y = make_classification(
        n_samples=300, n_features=5, n_informative=3,
        n_redundant=1, random_state=42
    )

    print(f"\n数据集: 5特征二分类, 300样本")

    print(f"\n1. 交叉验证")
    for model_name, model in [
        ("逻辑回归", LogisticRegression(max_iter=1000)),
        ("SVM (线性)", SVC(kernel='linear')),
        ("随机森林", RandomForestClassifier(n_estimators=50, random_state=42)),
    ]:
        scores = cross_val_score(model, X, y, cv=5, scoring='accuracy')
        print(f"   {model_name}: 准确率 = {scores.mean():.4f} ± {scores.std():.4f}")

    print(f"\n2. Pipeline 防止数据泄露")
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('svm', SVC(kernel='rbf', C=1.0, random_state=42)),
    ])
    scores_pipe = cross_val_score(pipeline, X, y, cv=5, scoring='accuracy')
    print(f"   Pipeline (标准化+SVM): {scores_pipe.mean():.4f} ± {scores_pipe.std():.4f}")
    print(f"   Pipeline 自动在每折上 fit 标准化器, 无数据泄露")

    print(f"\n3. GridSearchCV 调参")
    param_grid = {
        'svm__C': [0.1, 1, 10],
        'svm__gamma': [0.1, 1, 10],
    }
    grid = GridSearchCV(pipeline, param_grid, cv=5, scoring='accuracy', n_jobs=-1)
    grid.fit(X, y)
    print(f"   最优参数: {grid.best_params_}")
    print(f"   最优准确率: {grid.best_score_:.4f}")

    print(f"\n4. 随机森林调参")
    rf_param_grid = {
        'n_estimators': [50, 100],
        'max_depth': [3, 5, None],
        'min_samples_leaf': [1, 2, 4],
    }
    rf_grid = GridSearchCV(
        RandomForestClassifier(random_state=42),
        rf_param_grid, cv=5, scoring='accuracy', n_jobs=-1
    )
    rf_grid.fit(X, y)
    print(f"   最优参数: {rf_grid.best_params_}")
    print(f"   最优准确率: {rf_grid.best_score_:.4f}")

    print(f"\n5. 评估注意事项")
    print(f"   - 绝不能用测试集信息指导训练 (数据泄露)")
    print(f"   - 所有预处理必须 fit 在训练集上")
    print(f"   - 交叉验证比单次划分更可靠")
    print(f"   - 只看测试集/交叉验证指标才能反映泛化能力")
    print(f"   - 类别不平衡时用 F1 而非 Accuracy")


if __name__ == "__main__":
    test_evaluation()