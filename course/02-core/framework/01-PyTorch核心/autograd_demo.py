import torch


def demo_autograd_basics():
    """演示 autograd 基础"""
    print("=" * 60)
    print("Autograd 基础")
    print("=" * 60)

    # 简单的链式求导
    x = torch.tensor(2.0, requires_grad=True)
    y = x ** 2 + 3 * x + 1
    y.backward()
    print(f"\n  y = x² + 3x + 1, x=2.0")
    print(f"  dy/dx (手动: 2x+3 = 7): {x.grad.item():.4f}")

    # 矩阵运算的梯度
    print("\n  矩阵运算梯度:")
    W = torch.randn(3, 4, requires_grad=True)
    b = torch.randn(4, requires_grad=True)
    x = torch.randn(2, 3)
    y = x @ W + b
    loss = y.sum()
    loss.backward()
    print(f"  W.grad shape: {W.grad.shape}")
    print(f"  b.grad shape: {b.grad.shape}")
    print(f"  W.grad 非零元素数: {(W.grad != 0).sum().item()}")


def demo_requires_grad_control():
    """演示 requires_grad 的控制"""
    print("\n" + "=" * 60)
    print("requires_grad 控制")
    print("=" * 60)

    x = torch.randn(3, requires_grad=True)

    # with torch.no_grad()
    with torch.no_grad():
        y = x * 2
        print(f"\n  no_grad 下 y.requires_grad: {y.requires_grad}")

    # torch.no_grad() 之外
    y = x * 2
    print(f"  默认下 y.requires_grad: {y.requires_grad}")

    # detach
    z = y.detach()
    print(f"  detach 后 z.requires_grad: {z.requires_grad}")

    # 临时启用梯度
    x_frozen = torch.randn(3)
    with torch.enable_grad():
        x_frozen.requires_grad_(True)
        y = x_frozen ** 2
        y.sum().backward()
        print(f"  临时启用梯度: x_frozen.grad={x_frozen.grad}")


def demo_compute_graph():
    """演示动态计算图"""
    print("\n" + "=" * 60)
    print("动态计算图")
    print("=" * 60)

    model = torch.nn.Sequential(
        torch.nn.Linear(4, 8),
        torch.nn.ReLU(),
        torch.nn.Linear(8, 2),
    )

    x = torch.randn(3, 4)
    y = model(x)
    loss = y.sum()

    print(f"\n  loss.grad_fn: {loss.grad_fn}")
    print(f"  loss.grad_fn.next_functions:")
    for i, fn in enumerate(loss.grad_fn.next_functions):
        print(f"    [{i}]: {fn}")

    # 反向传播后计算图被释放
    loss.backward()
    print(f"\n  反向传播后 loss.grad_fn: {loss.grad_fn}")

    # 再次前向，构建新图
    y2 = model(x)
    loss2 = y2.sum()
    print(f"  重新前向后 loss2.grad_fn: {loss2.grad_fn}")


def demo_gradient_accumulation():
    """演示梯度累加"""
    print("\n" + "=" * 60)
    print("梯度累加与 zero_grad")
    print("=" * 60)

    model = torch.nn.Linear(3, 2)
    x = torch.randn(4, 3)
    target = torch.randn(4, 2)

    # 不清零梯度，梯度会累加
    loss1 = ((model(x) - target) ** 2).mean()
    loss1.backward()
    grad_first = model.weight.grad.clone()
    print(f"\n  首次 backward 后 weight.grad 均值: {grad_first.mean().item():.6f}")

    loss2 = ((model(x) - target) ** 2).mean()
    loss2.backward()
    grad_second = model.weight.grad.clone()
    print(f"  二次 backward 后 weight.grad 均值: {grad_second.mean().item():.6f}")
    print(f"  梯度累加了 (应该是2倍): {(grad_second / grad_first).abs().mean().item():.4f}")

    # 使用 zero_grad 清零
    model.zero_grad()
    loss3 = ((model(x) - target) ** 2).mean()
    loss3.backward()
    grad_third = model.weight.grad.clone()
    print(f"  zero_grad 后 weight.grad 均值: {grad_third.mean().item():.6f}")


if __name__ == "__main__":
    demo_autograd_basics()
    demo_requires_grad_control()
    demo_compute_graph()
    demo_gradient_accumulation()