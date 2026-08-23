import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from activations import sigmoid, tanh, relu, gelu, swish


def plot_activation_functions():
    """
    绘制所有激活函数曲线
    """
    x = torch.linspace(-6, 6, 500)

    plt.figure(figsize=(12, 8))

    plt.subplot(2, 2, 1)
    plt.plot(x.numpy(), sigmoid(x).numpy(), "b-", linewidth=2)
    plt.title("Sigmoid")
    plt.grid(True, alpha=0.3)
    plt.ylim(-0.1, 1.1)

    plt.subplot(2, 2, 2)
    plt.plot(x.numpy(), tanh(x).numpy(), "r-", linewidth=2)
    plt.title("Tanh")
    plt.grid(True, alpha=0.3)
    plt.ylim(-1.1, 1.1)

    plt.subplot(2, 2, 3)
    plt.plot(x.numpy(), relu(x).numpy(), "g-", linewidth=2, label="ReLU")
    plt.plot(x.numpy(), F.leaky_relu(x, 0.1).numpy(), "b--", linewidth=1.5, label="LeakyReLU")
    plt.title("ReLU / LeakyReLU")
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.subplot(2, 2, 4)
    plt.plot(x.numpy(), gelu(x).numpy(), "m-", linewidth=2, label="GELU")
    plt.plot(x.numpy(), swish(x).numpy(), "c--", linewidth=1.5, label="Swish")
    plt.title("GELU / Swish")
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.suptitle("激活函数形状对比", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig("activations.png", dpi=100, bbox_inches="tight")
    print("激活函数曲线已保存为 activations.png")
    plt.close()


def plot_activation_gradients():
    """
    绘制激活函数的导数曲线
    """
    x = torch.linspace(-6, 6, 500)

    plt.figure(figsize=(10, 6))

    # 计算各导数
    sig_grad = sigmoid(x) * (1 - sigmoid(x))
    tanh_grad = 1 - tanh(x) ** 2
    relu_grad = (x > 0).float()
    swish_grad = sigmoid(x) + x * sigmoid(x) * (1 - sigmoid(x))

    plt.plot(x.numpy(), sig_grad.numpy(), "b-", linewidth=2, label="Sigmoid'")
    plt.plot(x.numpy(), tanh_grad.numpy(), "r-", linewidth=2, label="Tanh'")
    plt.plot(x.numpy(), relu_grad.numpy(), "g-", linewidth=2, label="ReLU'")
    plt.plot(x.numpy(), swish_grad.numpy(), "c--", linewidth=2, label="Swish'")

    plt.title("激活函数导数对比", fontsize=14, fontweight="bold")
    plt.xlabel("x")
    plt.ylabel("导数值")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.ylim(-0.5, 2)
    plt.axhline(y=0, color="k", linewidth=0.5)
    plt.axvline(x=0, color="k", linewidth=0.5)

    plt.tight_layout()
    plt.savefig("activation_gradients.png", dpi=100, bbox_inches="tight")
    print("激活函数导数曲线已保存为 activation_gradients.png")
    plt.close()


def plot_loss_comparison():
    """
    对比不同损失函数在分类任务上的表现
    """
    torch.manual_seed(42)

    # 模拟一个简单的分类训练过程
    n_samples, n_features, n_classes = 100, 20, 3
    X = torch.randn(n_samples, n_features)
    y = torch.randint(0, n_classes, (n_samples,))

    # 用两种损失训练
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for ax, (loss_name, criterion) in zip(axes, [
        ("CrossEntropy", torch.nn.CrossEntropyLoss()),
        ("Focal Loss (γ=2.0)", None),
    ]):
        model = torch.nn.Sequential(
            torch.nn.Linear(n_features, 64),
            torch.nn.ReLU(),
            torch.nn.Linear(64, n_classes),
        )
        optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
        losses = []
        for epoch in range(200):
            optimizer.zero_grad()
            logits = model(X)
            if criterion is not None:
                loss = criterion(logits, y)
            else:
                from losses import focal_loss
                loss = focal_loss(logits, y, gamma=2.0)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())

        ax.plot(losses, linewidth=2)
        ax.set_title(f"{loss_name} 训练曲线")
        ax.set_xlabel("轮次")
        ax.set_ylabel("损失")
        ax.grid(True, alpha=0.3)

    plt.suptitle("交叉熵 vs Focal Loss 收敛对比", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig("loss_comparison.png", dpi=100, bbox_inches="tight")
    print("损失函数对比图已保存为 loss_comparison.png")
    plt.close()


if __name__ == "__main__":
    plot_activation_functions()
    plot_activation_gradients()
    plot_loss_comparison()