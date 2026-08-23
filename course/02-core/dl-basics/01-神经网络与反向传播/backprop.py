import torch


def sigmoid(x):
    """Sigmoid 激活函数"""
    return 1.0 / (1.0 + torch.exp(-x))


def sigmoid_derivative(x):
    """Sigmoid 导数"""
    s = sigmoid(x)
    return s * (1 - s)


def relu(x):
    """ReLU 激活函数"""
    return torch.maximum(x, torch.tensor(0.0))


def relu_derivative(x):
    """ReLU 导数"""
    return (x > 0).float()


def tanh(x):
    """Tanh 激活函数"""
    return torch.tanh(x)


def tanh_derivative(x):
    """Tanh 导数"""
    return 1 - torch.tanh(x) ** 2


def forward_pass(x, W1, b1, W2, b2, activation="sigmoid"):
    """
    两层 MLP 前向传播（手动实现）

    参数:
        x: 输入张量 (batch, in_dim)
        W1, b1: 第一层权重和偏置
        W2, b2: 第二层权重和偏置
        activation: 激活函数类型

    返回:
        y_hat: 预测输出
        cache: 前向传播缓存（用于反向传播）
    """
    act_fn = {"sigmoid": sigmoid, "relu": relu, "tanh": tanh}[activation]

    z1 = x @ W1 + b1
    a1 = act_fn(z1)
    z2 = a1 @ W2 + b2
    y_hat = act_fn(z2)

    cache = {"x": x, "z1": z1, "a1": a1, "z2": z2, "y_hat": y_hat, "W1": W1, "W2": W2}
    return y_hat, cache


def backward_pass(cache, y, activation="sigmoid"):
    """
    两层 MLP 反向传播（手动实现）

    参数:
        cache: 前向传播缓存
        y: 真实标签
        activation: 激活函数类型

    返回:
        grads: 各参数的梯度字典
    """
    act_deriv = {
        "sigmoid": sigmoid_derivative,
        "relu": relu_derivative,
        "tanh": tanh_derivative,
    }[activation]

    y_hat = cache["y_hat"]
    z1 = cache["z1"]
    a1 = cache["a1"]
    z2 = cache["z2"]
    x = cache["x"]
    W2 = cache["W2"]

    batch_size = x.shape[0]
    out_dim = y_hat.shape[1]

    # 输出层误差 δ2 = (y_hat - y) ⊙ σ'(z2)
    # loss = 0.5 * MSE = 0.5 * mean((y_hat - y)^2)
    # d_loss/d_yhat = (y_hat - y) / (batch_size * out_dim)
    d_loss_d_yhat = (y_hat - y) / (batch_size * out_dim)
    delta2 = d_loss_d_yhat * act_deriv(z2)

    # 第二层参数梯度
    dW2 = a1.T @ delta2
    db2 = delta2.sum(dim=0)

    # 隐藏层误差 δ1 = (W2^T @ δ2) ⊙ σ'(z1)
    delta1 = (delta2 @ W2.T) * act_deriv(z1)

    # 第一层参数梯度
    dW1 = x.T @ delta1
    db1 = delta1.sum(dim=0)

    grads = {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}
    return grads


def train_manual_mlp(X, y, in_dim, hid_dim, out_dim, epochs=500, lr=0.01, activation="sigmoid"):
    """
    使用手动实现的反向传播训练 MLP

    参数:
        X: 输入特征 (n_samples, in_dim)
        y: 标签 (n_samples, out_dim)
        in_dim, hid_dim, out_dim: 网络各层维度
        epochs: 训练轮数
        lr: 学习率
        activation: 激活函数类型

    返回:
        losses: 每轮损失记录
        W1, b1, W2, b2: 训练后的参数
    """
    torch.manual_seed(42)
    W1 = torch.randn(in_dim, hid_dim) * 0.1
    b1 = torch.zeros(hid_dim)
    W2 = torch.randn(hid_dim, out_dim) * 0.1
    b2 = torch.zeros(out_dim)

    losses = []
    for epoch in range(epochs):
        y_hat, cache = forward_pass(X, W1, b1, W2, b2, activation)
        loss_val = 0.5 * ((y_hat - y) ** 2).mean()
        grads = backward_pass(cache, y, activation)

        W1 -= lr * grads["W1"]
        b1 -= lr * grads["b1"]
        W2 -= lr * grads["W2"]
        b2 -= lr * grads["b2"]

        losses.append(loss_val.item())
        if (epoch + 1) % 100 == 0:
            print(f"轮次 {epoch+1:3d}/{epochs}, 损失: {loss_val.item():.6f}")

    return losses, W1, b1, W2, b2