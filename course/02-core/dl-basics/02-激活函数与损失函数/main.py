import torch
import torch.nn as nn
import torch.nn.functional as F
from activations import (
    sigmoid, sigmoid_grad, tanh, tanh_grad,
    relu, relu_grad, gelu, swish,
)
from losses import (
    mse_loss, cross_entropy_loss, cross_entropy_manual,
    focal_loss, triplet_loss, demo_losses,
)


def demo_activations():
    """演示各种激活函数"""
    print("=" * 60)
    print("【演示1】激活函数形状与特点")
    print("=" * 60)

    x = torch.tensor([-3.0, -1.0, 0.0, 1.0, 3.0])
    print(f"\n测试输入: {x}")
    print(f"\n  Sigmoid:  {sigmoid(x)}   → 输出 (0,1)，易梯度消失")
    print(f"  Tanh:     {tanh(x)}   → 输出 (-1,1)，零中心")
    print(f"  ReLU:     {relu(x)}   → 计算快，有死亡 ReLU 问题")
    print(f"  GELU:     {gelu(x)}   → 平滑近似 ReLU，Transformer 常用")
    print(f"  Swish:    {swish(x)}   → 自门控，负区有轻微下凹")


def demo_activation_gradients():
    """演示激活函数的导数"""
    print("\n" + "=" * 60)
    print("【演示2】激活函数导数")
    print("=" * 60)

    x = torch.tensor([-3.0, -1.0, 0.0, 1.0, 3.0])
    print(f"\n测试输入: {x}")
    print(f"\n  Sigmoid': {sigmoid_grad(x)}")
    print(f"  Tanh':    {tanh_grad(x)}")
    print(f"  ReLU':    {relu_grad(x)}")


def demo_loss_functions():
    """演示各种损失函数"""
    print("\n" + "=" * 60)
    print("【演示3】损失函数计算")
    print("=" * 60)
    demo_losses()


def demo_cross_entropy_stability():
    """演示交叉熵数值稳定性"""
    print("\n" + "=" * 60)
    print("【演示4】交叉熵数值稳定性")
    print("=" * 60)

    logits = torch.tensor([[1000.0, 1000.0, 1000.0],
                           [-1000.0, -1000.0, -1000.0]])
    targets = torch.tensor([0, 1])

    loss_stable = F.cross_entropy(logits, targets)
    loss_manual = cross_entropy_manual(logits, targets)
    print(f"\n极端 logits 下的交叉熵：")
    print(f"  PyTorch 稳定版: {loss_stable.item():.6f}")
    print(f"  手动稳定版:     {loss_manual.item():.6f}")

    # 若直接 softmax + log 会怎样？
    softmax_out = torch.softmax(logits, dim=1)
    print(f"\n  softmax 输出 (含溢出风险):")
    print(f"    {softmax_out}")
    print(f"  log(softmax) 可能产生 -inf")


def demo_focal_loss_imbalance():
    """演示 Focal Loss 处理类别不平衡"""
    print("\n" + "=" * 60)
    print("【演示5】Focal Loss 处理类别不平衡")
    print("=" * 60)

    torch.manual_seed(42)
    logits = torch.randn(10, 3)
    targets = torch.tensor([0, 0, 0, 0, 0, 0, 0, 0, 1, 2])

    ce_loss = F.cross_entropy(logits, targets)
    fl_loss = focal_loss(logits, targets, gamma=2.0)

    print(f"\n  标准交叉熵:   {ce_loss.item():.6f}")
    print(f"  Focal Loss:   {fl_loss.item():.6f} (γ=2.0)")
    print(f"  Focal Loss:   {focal_loss(logits, targets, gamma=0.0).item():.6f} (γ=0.0, 等价于 CE)")


def demo_triplet_loss():
    """演示 Triplet Loss"""
    print("\n" + "=" * 60)
    print("【演示6】Triplet Loss")
    print("=" * 60)

    torch.manual_seed(42)
    anchor = torch.randn(4, 32)
    positive = anchor + torch.randn(4, 32) * 0.2
    negative = torch.randn(4, 32)

    loss = triplet_loss(anchor, positive, negative, margin=1.0)
    print(f"\n  锚点-正样本平均距离: {torch.norm(anchor - positive, dim=1).mean():.4f}")
    print(f"  锚点-负样本平均距离: {torch.norm(anchor - negative, dim=1).mean():.4f}")
    print(f"  Triplet Loss (margin=1.0): {loss.item():.4f}")


def demo_comparison_training():
    """对比不同激活函数在分类任务上的表现"""
    print("\n" + "=" * 60)
    print("【演示7】不同激活函数训练对比")
    print("=" * 60)

    torch.manual_seed(42)
    X = torch.randn(200, 10)
    y = (X[:, 0] + X[:, 1] > 0).long()

    for act_name, act_fn in [("ReLU", nn.ReLU()), ("Tanh", nn.Tanh()), ("Sigmoid", nn.Sigmoid())]:
        model = nn.Sequential(
            nn.Linear(10, 64),
            act_fn,
            nn.Linear(64, 32),
            act_fn,
            nn.Linear(32, 2),
        )
        optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
        criterion = nn.CrossEntropyLoss()

        for epoch in range(100):
            optimizer.zero_grad()
            logits = model(X)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

        with torch.no_grad():
            preds = logits.argmax(dim=1)
            acc = (preds == y).float().mean().item()
            print(f"  {act_name:<8}: 最终损失={loss.item():.4f}, 准确率={acc:.4f}")


if __name__ == "__main__":
    demo_activations()
    demo_activation_gradients()
    demo_loss_functions()
    demo_cross_entropy_stability()
    demo_focal_loss_imbalance()
    demo_triplet_loss()
    demo_comparison_training()