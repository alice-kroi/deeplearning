import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from linear_models import test_linear_models
from svm_demo import test_svm
from trees import test_trees
from metrics import test_metrics
from evaluation import test_evaluation


def main():
    print("=" * 60)
    print("监督学习 - 课程代码演示")
    print("=" * 60)

    test_linear_models()
    print()
    test_svm()
    print()
    test_trees()
    print()
    test_metrics()
    print()
    test_evaluation()

    print("\n" + "=" * 60)
    print("课程要点总结:")
    print("=" * 60)
    print("1. 监督学习 = 从带标签数据学映射, 回归预测连续值, 分类预测类别")
    print("2. 线性回归有闭式解; 逻辑回归用 sigmoid + 交叉熵, 无闭式解")
    print("3. SVM 找最大间隔, 核技巧映射高维; 决策树 if-else 递归分裂")
    print("4. 评估: 回归用 MSE/R², 分类用 Accuracy/Precision/Recall/F1")
    print("5. 类别不平衡时关注 F1, 调整阈值在精确率/召回率间权衡")
    print("6. 严禁数据泄露: 预处理只 fit 在训练集上")


if __name__ == "__main__":
    main()