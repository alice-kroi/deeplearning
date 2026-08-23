import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)


def test_metrics():
    print("=" * 50)
    print("分类模型评估指标演示")
    print("=" * 50)

    y_true = np.array([1, 1, 1, 1, 1, 0, 0, 0, 0, 0])
    y_perfect = np.array([1, 1, 1, 1, 1, 0, 0, 0, 0, 0])
    y_good = np.array([1, 1, 1, 0, 1, 0, 0, 1, 0, 0])
    y_bad = np.array([1, 0, 1, 0, 1, 0, 1, 0, 1, 0])

    print(f"\n真实标签: {y_true}")
    print(f"完美预测: {y_perfect}")
    print(f"较好预测: {y_good}")
    print(f"较差预测: {y_bad}")

    for name, y_pred in [("完美", y_perfect), ("较好", y_good), ("较差", y_bad)]:
        print(f"\n{name}预测:")
        print(f"   准确率 Accuracy:  {accuracy_score(y_true, y_pred):.4f}")
        print(f"   精确率 Precision: {precision_score(y_true, y_pred):.4f}")
        print(f"   召回率 Recall:    {recall_score(y_true, y_pred):.4f}")
        print(f"   F1 分数:          {f1_score(y_true, y_pred):.4f}")

    print(f"\n混淆矩阵 (较好预测):")
    cm = confusion_matrix(y_true, y_good)
    print(f"   TN={cm[0,0]:<3}  FP={cm[0,1]:<3}")
    print(f"   FN={cm[1,0]:<3}  TP={cm[1,1]:<3}")

    print(f"\n分类报告 (较好预测):")
    print(classification_report(y_true, y_good, target_names=["负类", "正类"]))

    print(f"\n关键指标直觉:")
    print(f"   Accuracy  = (TP+TN)/(TP+TN+FP+FN)")
    print(f"   Precision = TP/(TP+FP)  预测为正的有多少是真的")
    print(f"   Recall    = TP/(TP+FN)  真实为正的有多少被找出")
    print(f"   F1        = 2·P·R/(P+R) 精确率与召回率的调和平均")

    print(f"\n精确率 vs 召回率权衡:")
    print(f"   - 医疗诊断: 重视召回率 (少漏诊)")
    print(f"   - 垃圾邮件: 重视精确率 (少误杀)")
    print(f"   - 调整决策阈值可在两者间权衡")

    print(f"\n类别不平衡问题:")
    y_imb = np.array([1] * 95 + [0] * 5)
    y_imb_pred = np.array([1] * 100)
    print(f"   95个正样本, 5个负样本")
    print(f"   全预测正类:")
    print(f"     Accuracy:  {accuracy_score(y_imb, y_imb_pred):.4f} (看似很高)")
    print(f"     Precision: {precision_score(y_imb, y_imb_pred, zero_division=0):.4f}")
    print(f"     Recall:    {recall_score(y_imb, y_imb_pred):.4f}")
    print(f"     F1:        {f1_score(y_imb, y_imb_pred, zero_division=0):.4f}")
    print(f"   准确率 95% 但模型毫无价值! 必须看 F1")


if __name__ == "__main__":
    test_metrics()