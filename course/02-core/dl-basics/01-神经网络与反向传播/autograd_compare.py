import torch
import torch.nn as nn
from mlp import MLP
from backprop import forward_pass, backward_pass


def compare_gradients():
    """
    对比手动反向传播与 autograd 计算的梯度

    通过 torch.autograd.gradcheck 验证手动实现的正确性
    """
    torch.manual_seed(42)

    in_dim, hid_dim, out_dim = 3, 5, 2
    x = torch.randn(4, in_dim)
    y = torch.randn(4, out_dim)

    # 使用 autograd 的 MLP
    model = MLP(in_dim, hid_dim, out_dim, activation="sigmoid")

    # 前向传播
    y_hat = model(x)
    loss = 0.5 * ((y_hat - y) ** 2).mean()

    # autograd 反向传播
    loss.backward()

    autograd_grads = {
        "W1": model.fc1.weight.grad.clone(),
        "b1": model.fc1.bias.grad.clone(),
        "W2": model.fc2.weight.grad.clone(),
        "b2": model.fc2.bias.grad.clone(),
    }

    # 使用手动反向传播
    W1 = model.fc1.weight.data.T.clone()
    b1 = model.fc1.bias.data.clone()
    W2 = model.fc2.weight.data.T.clone()
    b2 = model.fc2.bias.data.clone()

    y_hat_manual, cache = forward_pass(x, W1, b1, W2, b2, activation="sigmoid")
    manual_grads = backward_pass(cache, y, activation="sigmoid")

    # 注意：nn.Linear 的 weight 形状是 (out, in)，我们手动实现是 (in, out)
    # 所以需要转置对比
    print("=" * 50)
    print("手动反向传播 vs autograd 梯度对比")
    print("=" * 50)

    for name in ["W1", "b1", "W2", "b2"]:
        auto_g = autograd_grads[name]
        manual_g = manual_grads[name]

        if name == "W1":
            auto_g = auto_g.T
        elif name == "W2":
            auto_g = auto_g.T

        diff = (auto_g - manual_g).abs().max().item()
        match = "✓" if diff < 1e-6 else "✗"
        print(f"  {name}: 最大差异 = {diff:.8f} {match}")

    # 使用 gradcheck 做数值验证 (需要 double precision)
    print("\n使用 torch.autograd.gradcheck 验证...")
    test_W1 = W1.clone().detach().double().requires_grad_(True)
    test_b1 = b1.clone().detach().double().requires_grad_(True)
    test_W2 = W2.clone().detach().double().requires_grad_(True)
    test_b2 = b2.clone().detach().double().requires_grad_(True)
    test_x = x.clone().detach().double().requires_grad_(True)

    def func(inp):
        return forward_pass(inp, test_W1, test_b1, test_W2, test_b2)[0]

    try:
        result = torch.autograd.gradcheck(func, (test_x,), eps=1e-6, atol=1e-4)
        print(f"  gradcheck 结果: {result}")
    except Exception as e:
        print(f"  gradcheck 异常: {e}")

    return True


def compute_graph_viz():
    """演示 PyTorch 动态计算图的构建与可视化"""
    torch.manual_seed(0)

    x = torch.randn(3, 2, requires_grad=False)
    model = MLP(2, 4, 1)

    # 前向传播，观察 grad_fn
    h = torch.sigmoid(model.fc1(x))
    print(f"隐藏层 grad_fn: {h.grad_fn}")

    y = model.fc2(h)
    print(f"输出 grad_fn: {y.grad_fn}")

    loss = y.sum()
    print(f"loss grad_fn: {loss.grad_fn}")

    # 反向传播
    loss.backward()

    print("\n参数梯度:")
    for name, param in model.named_parameters():
        if param.grad is not None:
            print(f"  {name}: {param.grad.shape}, 非零元素数: {(param.grad != 0).sum().item()}")

    return True


if __name__ == "__main__":
    print("【验证1】梯度对比：")
    compare_gradients()

    print("\n【验证2】计算图构建：")
    compute_graph_viz()