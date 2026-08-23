import torch
import torch.nn as nn


class SimpleLinear(nn.Module):
    """
    自定义简单线性层

    展示如何继承 nn.Module 创建自定义层
    """

    def __init__(self, in_features, out_features, bias=True):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_features, in_features) * 0.01)
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter("bias", None)

    def forward(self, x):
        return x @ self.weight.T + self.bias


class CustomNormLayer(nn.Module):
    """
    自定义归一化层

    使用 register_buffer 保存非学习参数
    """

    def __init__(self, num_features, momentum=0.1):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(num_features))
        self.beta = nn.Parameter(torch.zeros(num_features))
        self.momentum = momentum
        self.register_buffer("running_mean", torch.zeros(num_features))
        self.register_buffer("running_var", torch.ones(num_features))
        self.register_buffer("num_batches_tracked", torch.tensor(0, dtype=torch.long))

    def forward(self, x):
        if self.training:
            batch_mean = x.mean(dim=0)
            batch_var = x.var(dim=0, unbiased=False)
            self.running_mean = (1 - self.momentum) * self.running_mean + self.momentum * batch_mean
            self.running_var = (1 - self.momentum) * self.running_var + self.momentum * batch_var
            self.num_batches_tracked += 1
            x_norm = (x - batch_mean) / torch.sqrt(batch_var + 1e-5)
        else:
            x_norm = (x - self.running_mean) / torch.sqrt(self.running_var + 1e-5)
        return self.gamma * x_norm + self.beta


class MyMLP(nn.Module):
    """
    使用自定义层搭建的 MLP
    """

    def __init__(self, in_dim, hid_dim, out_dim):
        super().__init__()
        self.fc1 = SimpleLinear(in_dim, hid_dim)
        self.norm1 = CustomNormLayer(hid_dim)
        self.act = nn.ReLU()
        self.fc2 = SimpleLinear(hid_dim, out_dim)

    def forward(self, x):
        x = self.fc1(x)
        x = self.norm1(x)
        x = self.act(x)
        x = self.fc2(x)
        return x


def demo_custom_layer():
    """演示自定义层的使用"""
    print("=" * 60)
    print("自定义 nn.Module 层")
    print("=" * 60)

    # 测试 SimpleLinear
    print("\n1. SimpleLinear 层:")
    layer = SimpleLinear(4, 2)
    x = torch.randn(3, 4)
    out = layer(x)
    print(f"   输入: {x.shape}")
    print(f"   输出: {out.shape}")
    print(f"   参数数量: {sum(p.numel() for p in layer.parameters())}")

    # 测试 CustomNormLayer
    print("\n2. CustomNormLayer 层:")
    norm = CustomNormLayer(8)
    norm.train()
    x = torch.randn(16, 8) * 5 + 3
    out = norm(x)
    print(f"   输入均值: {x.mean(dim=0)[:3]}")
    print(f"   输出均值: {out.mean(dim=0)[:3]}")
    print(f"   running_mean: {norm.running_mean[:3]}")
    print(f"   num_batches_tracked: {norm.num_batches_tracked}")

    # 测试完整 MLP
    print("\n3. 自定义 MLP:")
    model = MyMLP(10, 32, 2)
    print(f"   模型结构:\n{model}")
    x = torch.randn(4, 10)
    out = model(x)
    print(f"\n   输出形状: {out.shape}")

    # 训练一步
    target = torch.randint(0, 2, (4,))
    loss = nn.CrossEntropyLoss()(out, target)
    loss.backward()
    print(f"   损失: {loss.item():.4f}")
    print(f"   fc1.weight.grad 形状: {model.fc1.weight.grad.shape}")


if __name__ == "__main__":
    demo_custom_layer()