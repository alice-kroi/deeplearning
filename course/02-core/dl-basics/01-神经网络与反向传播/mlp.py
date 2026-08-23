import torch
import torch.nn as nn


class MLP(nn.Module):
    """
    多层感知机（MLP）

    结构：输入层 -> 隐藏层 -> 输出层
    激活函数默认使用 Sigmoid，也可改为 ReLU/Tanh 等
    """

    def __init__(self, in_dim, hid_dim, out_dim, activation="sigmoid"):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hid_dim)
        self.fc2 = nn.Linear(hid_dim, out_dim)

        activations = {
            "sigmoid": nn.Sigmoid(),
            "relu": nn.ReLU(),
            "tanh": nn.Tanh(),
            "gelu": nn.GELU(),
        }
        if activation not in activations:
            raise ValueError(f"不支持的激活函数: {activation}，可选: {list(activations.keys())}")
        self.act = activations[activation]

    def forward(self, x):
        h = self.act(self.fc1(x))
        out = self.act(self.fc2(h))
        return out


class MLP3Layer(nn.Module):
    """三层 MLP：输入 -> 隐藏1 -> 隐藏2 -> 输出"""

    def __init__(self, in_dim, hid1_dim, hid2_dim, out_dim):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hid1_dim)
        self.fc2 = nn.Linear(hid1_dim, hid2_dim)
        self.fc3 = nn.Linear(hid2_dim, out_dim)
        self.relu = nn.ReLU()

    def forward(self, x):
        h1 = self.relu(self.fc1(x))
        h2 = self.relu(self.fc2(h1))
        out = self.fc3(h2)
        return out


class MLPFromScratch:
    """
    从零实现的 MLP（不使用 nn.Module，仅用 Tensor 和 backward）

    用于理解反向传播的手动实现
    """

    def __init__(self, in_dim, hid_dim, out_dim, lr=0.01):
        self.W1 = torch.randn(in_dim, hid_dim, requires_grad=True) * 0.1
        self.b1 = torch.zeros(hid_dim, requires_grad=True)
        self.W2 = torch.randn(hid_dim, out_dim, requires_grad=True) * 0.1
        self.b2 = torch.zeros(out_dim, requires_grad=True)
        self.lr = lr

    def forward(self, x):
        self.z1 = x @ self.W1 + self.b1
        self.a1 = torch.sigmoid(self.z1)
        self.z2 = self.a1 @ self.W2 + self.b2
        self.a2 = torch.sigmoid(self.z2)
        return self.a2

    def loss(self, y_hat, y):
        return 0.5 * ((y_hat - y) ** 2).sum()

    def step(self):
        with torch.no_grad():
            self.W1 -= self.lr * self.W1.grad
            self.b1 -= self.lr * self.b1.grad
            self.W2 -= self.lr * self.W2.grad
            self.b2 -= self.lr * self.b2.grad
            self.W1.grad.zero_()
            self.b1.grad.zero_()
            self.W2.grad.zero_()
            self.b2.grad.zero_()