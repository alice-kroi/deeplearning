"""
01-神经网络与反向传播.py
========================
本脚本演示：
1. 从零实现一个简单的两层 MLP（仅用 torch.Tensor）
2. 手动实现前向传播与反向传播，与 PyTorch autograd 结果对比
3. 使用 nn.Module 搭建 MLP 并在合成二分类数据上训练
"""

import torch
import torch.nn as nn
import torch.optim as optim


# ============================================================
# 一、从零实现 MLP：手动前向 + 手动反向
# ============================================================
def manual_mlp_demo():
    """用 torch.Tensor 手动实现两层 MLP 的前向与反向传播"""
    print("=" * 60)
    print("一、手动实现两层 MLP 的前向与反向传播")
    print("=" * 60)

    torch.manual_seed(42)
    # 网络超参数
    in_dim, hid_dim, out_dim = 2, 4, 1

    # 初始化参数（需要梯度则 requires_grad=True）
    W1 = torch.randn(hid_dim, in_dim, requires_grad=True)
    b1 = torch.randn(hid_dim, requires_grad=True)
    W2 = torch.randn(out_dim, hid_dim, requires_grad=True)
    b2 = torch.randn(out_dim, requires_grad=True)

    # 输入与目标
    x = torch.randn(in_dim)
    y = torch.tensor([1.0])

    # ----- 前向传播 -----
    z1 = W1 @ x + b1            # 隐藏层线性变换
    h = torch.sigmoid(z1)       # 隐藏层激活
    z2 = W2 @ h + b2            # 输出层线性变换
    y_hat = torch.sigmoid(z2)   # 输出层激活
    loss = 0.5 * ((y_hat - y) ** 2).sum()
    print(f"前向: y_hat={y_hat.item():.4f}, loss={loss.item():.6f}")

    # ----- autograd 自动求梯度（用于验证） -----
    loss.backward()
    autograd_W1 = W1.grad.clone()
    autograd_W2 = W2.grad.clone()
    autograd_b1 = b1.grad.clone()
    autograd_b2 = b2.grad.clone()
    print(f"autograd W2.grad:\n{autograd_W2}")

    # ----- 手动反向传播（无 requires_grad，重新计算前向以便手推） -----
    with torch.no_grad():
        # 重新前向（与上面相同）
        z1_m = W1 @ x + b1
        h_m = torch.sigmoid(z1_m)
        z2_m = W2 @ h_m + b2
        y_hat_m = torch.sigmoid(z2_m)
        loss_m = 0.5 * ((y_hat_m - y) ** 2).sum()

        # 输出层误差 δ2 = (ŷ - y) ⊙ σ'(z2)
        delta2 = (y_hat_m - y) * y_hat_m * (1 - y_hat_m)
        # 输出层梯度
        grad_W2 = torch.outer(delta2, h_m)
        grad_b2 = delta2
        # 隐藏层误差 δ1 = (W2^T δ2) ⊙ σ'(z1)
        delta1 = (W2.t() @ delta2) * h_m * (1 - h_m)
        # 隐藏层梯度
        grad_W1 = torch.outer(delta1, x)
        grad_b1 = delta1

        print(f"手动 grad_W2:\n{grad_W2}")
        # 验证一致性
        print(f"W2 梯度最大误差: {(autograd_W2 - grad_W2).abs().max().item():.2e}")
        print(f"W1 梯度最大误差: {(autograd_W1 - grad_W1).abs().max().item():.2e}")
        print(f"b1 梯度最大误差: {(autograd_b1 - grad_b1).abs().max().item():.2e}")
        print(f"b2 梯度最大误差: {(autograd_b2 - grad_b2).abs().max().item():.2e}")


# ============================================================
# 二、用 nn.Module 搭建 MLP 并训练
# ============================================================
class MLP(nn.Module):
    """两层多层感知机"""

    def __init__(self, in_dim, hid_dim, out_dim):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hid_dim)
        self.fc2 = nn.Linear(hid_dim, out_dim)
        self.act = nn.Sigmoid()

    def forward(self, x):
        h = self.act(self.fc1(x))
        out = self.act(self.fc2(h))
        return out


def make_binary_data(n=200):
    """生成简单的二分类合成数据：两类同心圆环"""
    torch.manual_seed(0)
    # 类 0：内圈
    r0 = torch.randn(n) * 0.3 + 0.5
    theta0 = torch.rand(n) * 2 * torch.pi
    x0 = torch.stack([r0 * torch.cos(theta0), r0 * torch.sin(theta0)], dim=1)
    y0 = torch.zeros(n, 1)
    # 类 1：外圈
    r1 = torch.randn(n) * 0.3 + 2.0
    theta1 = torch.rand(n) * 2 * torch.pi
    x1 = torch.stack([r1 * torch.cos(theta1), r1 * torch.sin(theta1)], dim=1)
    y1 = torch.ones(n, 1)

    X = torch.cat([x0, x1], dim=0)
    Y = torch.cat([y0, y1], dim=0)
    # 打乱
    idx = torch.randperm(len(X))
    return X[idx], Y[idx]


def train_mlp_demo():
    print("\n" + "=" * 60)
    print("二、用 nn.Module + autograd 训练 MLP（二分类）")
    print("=" * 60)

    X, Y = make_binary_data(200)
    n_train = int(len(X) * 0.8)
    X_train, Y_train = X[:n_train], Y[:n_train]
    X_test, Y_test = X[n_train:], Y[n_train:]

    model = MLP(in_dim=2, hid_dim=16, out_dim=1)
    criterion = nn.BCELoss()  # 二分类交叉熵（输入需为概率）
    optimizer = optim.SGD(model.parameters(), lr=0.1, momentum=0.9)

    epochs = 200
    for epoch in range(epochs):
        optimizer.zero_grad()  # 梯度清零
        y_hat = model(X_train)
        loss = criterion(y_hat, Y_train)
        loss.backward()        # autograd 反向传播
        optimizer.step()       # 参数更新

        if (epoch + 1) % 50 == 0:
            with torch.no_grad():
                train_acc = ((y_hat > 0.5).float() == Y_train).float().mean().item()
                test_acc = ((model(X_test) > 0.5).float() == Y_test).float().mean().item()
            print(f"Epoch {epoch+1:3d} | loss={loss.item():.4f} | "
                  f"train_acc={train_acc:.3f} | test_acc={test_acc:.3f}")


# ============================================================
# 三、使用 gradcheck 数值验证 autograd 正确性
# ============================================================
def gradcheck_demo():
    print("\n" + "=" * 60)
    print("三、用 torch.autograd.gradcheck 数值验证反向传播")
    print("=" * 60)

    # 定义一个简单函数：z = sigmoid(W x + b)，对输入 x 求导
    def fn(x):
        # gradcheck 要求双精度以保证数值稳定
        W = torch.tensor([[1.0, 2.0], [-1.0, 0.5]], dtype=torch.double)
        b = torch.tensor([0.1, -0.2], dtype=torch.double)
        return torch.sigmoid(W @ x + b)

    x = torch.randn(2, dtype=torch.double, requires_grad=True)
    ok = torch.autograd.gradcheck(fn, (x,), eps=1e-6)
    print(f"gradcheck 通过: {ok}")


if __name__ == "__main__":
    manual_mlp_demo()
    train_mlp_demo()
    gradcheck_demo()
    print("\n全部演示完成。")
