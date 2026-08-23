import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from mlp import MLP
from backprop import train_manual_mlp


def plot_loss_curve():
    """
    绘制手动 MLP 训练的损失曲线
    """
    torch.manual_seed(42)

    # 生成合成二分类数据
    n_samples = 200
    X = torch.randn(n_samples, 2)
    y = (X[:, 0] * X[:, 1] > 0).float().unsqueeze(1)

    losses, W1, b1, W2, b2 = train_manual_mlp(
        X, y, in_dim=2, hid_dim=16, out_dim=1, epochs=300, lr=0.05, activation="sigmoid"
    )

    plt.figure(figsize=(10, 5))
    plt.plot(losses, "b-", linewidth=2)
    plt.xlabel("训练轮次")
    plt.ylabel("损失值")
    plt.title("手动反向传播 MLP 训练损失曲线")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("loss_curve.png", dpi=100)
    print("损失曲线已保存为 loss_curve.png")
    plt.close()


def plot_decision_boundary():
    """
    绘制 MLP 分类决策边界
    """
    torch.manual_seed(42)

    n_samples = 300
    X = torch.randn(n_samples, 2)
    y = (X[:, 0] ** 2 + X[:, 1] ** 2 < 1).float()

    model = MLP(2, 32, 1, activation="relu")
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    criterion = torch.nn.BCELoss()

    X_norm = (X - X.mean()) / X.std()

    for epoch in range(500):
        optimizer.zero_grad()
        y_hat = model(X_norm).squeeze()
        loss = criterion(y_hat, y)
        loss.backward()
        optimizer.step()

    # 绘制决策边界
    x_min, x_max = X_norm[:, 0].min() - 0.5, X_norm[:, 0].max() + 0.5
    y_min, y_max = X_norm[:, 1].min() - 0.5, X_norm[:, 1].max() + 0.5
    xx, yy = torch.meshgrid(
        torch.linspace(x_min, x_max, 100),
        torch.linspace(y_min, y_max, 100),
        indexing="ij",
    )

    grid = torch.stack([xx.ravel(), yy.ravel()], dim=1)
    with torch.no_grad():
        probs = model(grid).reshape(xx.shape)

    plt.figure(figsize=(8, 6))
    plt.contourf(xx.numpy(), yy.numpy(), probs.numpy(), levels=20, cmap="RdBu", alpha=0.6)
    plt.contour(xx.numpy(), yy.numpy(), probs.numpy(), levels=[0.5], colors="k", linewidths=2)

    mask = y == 0
    plt.scatter(X_norm[mask, 0], X_norm[mask, 1], c="blue", s=20, label="类0", alpha=0.7)
    plt.scatter(X_norm[~mask, 0], X_norm[~mask, 1], c="red", s=20, label="类1", alpha=0.7)

    plt.xlabel("特征1（归一化）")
    plt.ylabel("特征2（归一化）")
    plt.title("MLP 分类决策边界")
    plt.legend()
    plt.tight_layout()
    plt.savefig("decision_boundary.png", dpi=100)
    print("决策边界已保存为 decision_boundary.png")
    plt.close()


if __name__ == "__main__":
    plot_loss_curve()
    plot_decision_boundary()