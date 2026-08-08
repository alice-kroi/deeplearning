"""
02-激活函数与损失函数.py
========================
本脚本演示：
1. 五种激活函数的输出与导数对比
2. MSE / CrossEntropy / Focal Loss / Triplet Loss 的实现与使用
3. 数值稳定性问题与规避方法
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# 一、激活函数对比
# ============================================================
def activation_compare():
    print("=" * 60)
    print("一、激活函数对比")
    print("=" * 60)
    x = torch.linspace(-5, 5, 11)
    print(f"输入 x: {x.tolist()}")
    print(f"Sigmoid: {torch.sigmoid(x).tolist()}")
    print(f"Tanh:    {torch.tanh(x).tolist()}")
    print(f"ReLU:    {F.relu(x).tolist()}")
    print(f"GELU:    {F.gelu(x).tolist()}")
    # Swish = x * sigmoid(beta * x)，beta=1 即 SiLU
    print(f"Swish:   {F.silu(x).tolist()}")

    # 导数对比（通过 autograd 计算）
    x2 = torch.linspace(-5, 5, 11, requires_grad=True)
    y = F.gelu(x2)
    y.sum().backward()
    print(f"GELU 的导数: {x2.grad.tolist()}")


# ============================================================
# 二、损失函数实现与对比
# ============================================================
def mse_loss_demo():
    print("\n" + "=" * 60)
    print("二、MSE 损失（回归）")
    print("=" * 60)
    pred = torch.tensor([1.5, 2.0, 0.3])
    target = torch.tensor([1.0, 2.0, 0.5])
    mse = F.mse_loss(pred, target)             # 默认 mean
    print(f"预测: {pred.tolist()}, 真实: {target.tolist()}")
    print(f"MSE = {mse.item():.4f}")


def cross_entropy_demo():
    print("\n" + "=" * 60)
    print("三、CrossEntropy 损失（分类）")
    print("=" * 60)
    # 输入为 logits（未过 softmax），shape (batch, classes)
    logits = torch.tensor([[1.2, 0.4, -0.3],
                           [0.1, 2.5, 0.2]])
    target = torch.tensor([0, 1])  # 真实类索引
    loss = F.cross_entropy(logits, target)
    # 手动计算等价形式（验证）
    log_probs = F.log_softmax(logits, dim=1)
    manual_loss = -log_probs[range(len(target)), target].mean()
    print(f"CrossEntropy (F.cross_entropy): {loss.item():.4f}")
    print(f"手动 log_softmax + NLL:         {manual_loss.item():.4f}")
    print("（两者应相等，证明 F.cross_entropy 内部合并了 softmax + log）")


def focal_loss(logits, target, alpha=0.25, gamma=2.0):
    """
    Focal Loss 实现
    logits: (B, C)
    target: (B,) 类索引
    """
    # 用 log_softmax 保证数值稳定
    log_probs = F.log_softmax(logits, dim=1)
    probs = log_probs.exp()
    # 取出真实类的概率与对数概率
    pt = probs[range(len(target)), target]
    log_pt = log_probs[range(len(target)), target]
    loss = -alpha * (1 - pt) ** gamma * log_pt
    return loss.mean()


def focal_loss_demo():
    print("\n" + "=" * 60)
    print("四、Focal Loss（类别不平衡）")
    print("=" * 60)
    # 模拟类别不平衡：100 个样本中 90 个属于类 0
    torch.manual_seed(0)
    logits = torch.randn(100, 3)
    target = torch.cat([torch.zeros(90, dtype=torch.long),
                        torch.ones(10, dtype=torch.long)])
    ce = F.cross_entropy(logits, target)
    fl = focal_loss(logits, target, alpha=0.25, gamma=2.0)
    print(f"CrossEntropy: {ce.item():.4f}")
    print(f"Focal Loss:   {fl.item():.4f}")


def triplet_loss_demo():
    print("\n" + "=" * 60)
    print("五、Triplet Loss（度量学习）")
    print("=" * 60)
    # 随机生成 anchor / positive / negative 嵌入向量
    torch.manual_seed(0)
    anchor = torch.randn(8, 16)
    positive = anchor + 0.1 * torch.randn(8, 16)   # 与 anchor 相近
    negative = torch.randn(8, 16)                  # 与 anchor 不同

    # 方式一：使用 nn.TripletMarginLoss（默认使用欧氏距离）
    triplet = nn.TripletMarginLoss(margin=1.0, p=2)
    loss1 = triplet(anchor, positive, negative)
    print(f"nn.TripletMarginLoss (L2, margin=1.0): {loss1.item():.4f}")

    # 方式二：手动实现（cosine 距离版本）
    def cosine_triplet(a, p, n, margin=0.5):
        # 距离 = 1 - cosine相似度
        d_ap = 1 - F.cosine_similarity(a, p)
        d_an = 1 - F.cosine_similarity(a, n)
        return F.relu(d_ap - d_an + margin).mean()

    loss2 = cosine_triplet(anchor, positive, negative, margin=0.5)
    print(f"手动 cosine Triplet (margin=0.5):       {loss2.item():.4f}")


# ============================================================
# 三、数值稳定性示例
# ============================================================
def numerical_stability_demo():
    print("\n" + "=" * 60)
    print("六、数值稳定性：手动 softmax + log 的危险")
    print("=" * 60)
    # 极大的 logits 会让 exp 溢出
    big_logits = torch.tensor([1000.0, 1001.0, 1002.0])
    # 直接 softmax 会产生 inf
    softmax_direct = big_logits.exp() / big_logits.exp().sum()
    print(f"直接 softmax (溢出): {softmax_direct.tolist()}")
    # 用 log_softmax 稳定计算
    log_probs = F.log_softmax(big_logits, dim=0)
    print(f"log_softmax (稳定): {log_probs.exp().tolist()}")


if __name__ == "__main__":
    activation_compare()
    mse_loss_demo()
    cross_entropy_demo()
    focal_loss_demo()
    triplet_loss_demo()
    numerical_stability_demo()
    print("\n全部演示完成。")
