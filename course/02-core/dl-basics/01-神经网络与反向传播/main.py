import torch
import torch.nn as nn
from mlp import MLP, MLP3Layer, MLPFromScratch
from backprop import train_manual_mlp
from autograd_compare import compare_gradients


def demo_mlp_basic():
    """演示 MLP 的基本结构与前向传播"""
    print("=" * 60)
    print("【演示1】MLP 基本结构")
    print("=" * 60)

    model = MLP(in_dim=2, hid_dim=4, out_dim=2, activation="sigmoid")
    print(f"\n模型结构:\n{model}")

    x = torch.randn(3, 2)
    y_hat = model(x)
    print(f"\n输入形状: {x.shape}")
    print(f"输出形状: {y_hat.shape}")
    print(f"输出值: {y_hat}")


def demo_mlp_training():
    """使用 autograd 训练 MLP 完成二分类任务"""
    print("\n" + "=" * 60)
    print("【演示2】autograd 训练 MLP（二分类）")
    print("=" * 60)

    torch.manual_seed(42)

    n_samples = 200
    X = torch.randn(n_samples, 2)
    y = (X[:, 0] + X[:, 1] > 0).float().unsqueeze(1)

    model = MLP(2, 16, 1, activation="sigmoid")
    criterion = nn.BCELoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

    losses = []
    for epoch in range(300):
        optimizer.zero_grad()
        y_hat = model(X)
        loss = criterion(y_hat, y)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())

        if (epoch + 1) % 100 == 0:
            with torch.no_grad():
                preds = (y_hat > 0.5).float()
                acc = (preds == y).float().mean().item()
                print(f"轮次 {epoch+1:3d}: 损失={loss.item():.4f}, 准确率={acc:.4f}")


def demo_manual_training():
    """使用手动反向传播训练 MLP"""
    print("\n" + "=" * 60)
    print("【演示3】手动反向传播训练 MLP")
    print("=" * 60)

    torch.manual_seed(42)

    n_samples = 100
    X = torch.randn(n_samples, 2)
    y = (X[:, 0] * X[:, 1] > 0).float().unsqueeze(1)

    losses, W1, b1, W2, b2 = train_manual_mlp(
        X, y, in_dim=2, hid_dim=8, out_dim=1, epochs=200, lr=0.05, activation="sigmoid"
    )

    with torch.no_grad():
        z1 = X @ W1 + b1
        a1 = torch.sigmoid(z1)
        z2 = a1 @ W2 + b2
        y_hat = torch.sigmoid(z2)
        preds = (y_hat > 0.5).float()
        acc = (preds == y).float().mean().item()
        print(f"\n最终准确率: {acc:.4f}")


def demo_3layer_mlp():
    """演示三层 MLP 与更深网络"""
    print("\n" + "=" * 60)
    print("【演示4】三层 MLP")
    print("=" * 60)

    torch.manual_seed(42)
    model = MLP3Layer(2, 16, 8, 3)
    print(f"\n三层 MLP 结构:\n{model}")

    x = torch.randn(4, 2)
    y_hat = model(x)
    print(f"\n输出形状: {y_hat.shape}")

    target = torch.tensor([0, 1, 2, 1])
    criterion = nn.CrossEntropyLoss()
    loss = criterion(y_hat, target)
    print(f"\n交叉熵损失: {loss.item():.4f}")

    loss.backward()
    print(f"\n第一层权重梯度形状: {model.fc1.weight.grad.shape}")
    print("非零梯度数量:", (model.fc1.weight.grad != 0).sum().item())


def demo_comparison():
    """手动反向传播 vs autograd 验证"""
    print("\n" + "=" * 60)
    print("【演示5】梯度验证")
    print("=" * 60)
    compare_gradients()


if __name__ == "__main__":
    demo_mlp_basic()
    demo_mlp_training()
    demo_manual_training()
    demo_3layer_mlp()
    demo_comparison()