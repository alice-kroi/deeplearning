import torch
import torch.nn.functional as F


def sigmoid(x):
    """Sigmoid 激活函数: σ(x) = 1/(1+e^(-x))"""
    return torch.sigmoid(x)


def sigmoid_grad(x):
    """Sigmoid 导数: σ'(x) = σ(x)(1-σ(x))"""
    s = torch.sigmoid(x)
    return s * (1 - s)


def tanh(x):
    """Tanh 激活函数: tanh(x) = (e^x - e^(-x))/(e^x + e^(-x))"""
    return torch.tanh(x)


def tanh_grad(x):
    """Tanh 导数: tanh'(x) = 1 - tanh(x)^2"""
    return 1 - torch.tanh(x) ** 2


def relu(x):
    """ReLU 激活函数: max(0, x)"""
    return F.relu(x)


def relu_grad(x):
    """ReLU 导数: x > 0 时为 1，否则为 0"""
    return (x > 0).float()


def leaky_relu(x, negative_slope=0.01):
    """Leaky ReLU: x > 0 时为 x，否则为 negative_slope * x"""
    return F.leaky_relu(x, negative_slope=negative_slope)


def gelu(x):
    """GELU 激活函数: x * Φ(x)，其中 Φ 是标准正态分布 CDF"""
    return F.gelu(x)


def gelu_grad(x):
    """GELU 导数（近似）"""
    from math import sqrt
    return 0.5 * (1 + torch.erf(x / sqrt(2)) + x * torch.exp(-x ** 2 / 2) / sqrt(2 * 3.14159265))


def swish(x, beta=1.0):
    """Swish 激活函数: x * σ(βx)"""
    return x * torch.sigmoid(beta * x)


def swish_grad(x, beta=1.0):
    """Swish 导数"""
    s = torch.sigmoid(beta * x)
    return s + beta * x * s * (1 - s)


def demo_all_activations():
    """演示所有激活函数的形状"""
    x = torch.linspace(-5, 5, 100)

    print("=" * 60)
    print("激活函数对比 (x ∈ [-5, 5])")
    print("=" * 60)

    print(f"\n  x = {-5.0:5.1f} 到 {5.0:5.1f}，共 100 个点\n")
    print(f"  {'函数':<12} {'x=-3':>8} {'x=0':>8} {'x=3':>8}")
    print(f"  {'-'*12} {'-'*8} {'-'*8} {'-'*8}")

    test_x = torch.tensor([-3.0, 0.0, 3.0])
    for name, fn in [("Sigmoid", sigmoid), ("Tanh", tanh), ("ReLU", relu),
                     ("LeakyReLU", leaky_relu), ("GELU", gelu), ("Swish", swish)]:
        vals = fn(test_x)
        print(f"  {name:<12} {vals[0]:8.4f} {vals[1]:8.4f} {vals[2]:8.4f}")


def demo_gradients():
    """演示各激活函数在不同点的导数值"""
    print("\n" + "=" * 60)
    print("激活函数导数对比")
    print("=" * 60)

    test_x = torch.tensor([-2.0, -0.5, 0.0, 0.5, 2.0])
    print(f"\n  {'函数':<12} {'x=-2':>8} {'x=-0.5':>8} {'x=0':>8} {'x=0.5':>8} {'x=2':>8}")
    print(f"  {'-'*12} {'-'*8} {'-'*8} {'-'*8} {'-'*8} {'-'*8}")

    for name, fn in [("Sigmoid", sigmoid_grad), ("Tanh", tanh_grad),
                     ("ReLU", relu_grad), ("GELU", gelu_grad), ("Swish", swish_grad)]:
        vals = fn(test_x)
        print(f"  {name:<12} {vals[0]:8.4f} {vals[1]:8.4f} {vals[2]:8.4f} {vals[3]:8.4f} {vals[4]:8.4f}")


if __name__ == "__main__":
    demo_all_activations()
    demo_gradients()