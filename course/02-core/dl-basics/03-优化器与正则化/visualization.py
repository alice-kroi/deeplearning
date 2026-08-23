import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from optimizers import SGDManual, MomentumSGD, AdamManual, AdamWManual
from schedulers import CosineAnnealingWithWarmup


def plot_optimizer_comparison():
    """
    对比不同优化器的收敛曲线
    """
    torch.manual_seed(42)
    X = torch.randn(300, 10)
    y = (X.sum(dim=1) > 0).long()

    optim_configs = [
        ("SGD", lambda p: SGDManual(p, lr=0.1), "blue"),
        ("Momentum", lambda p: MomentumSGD(p, lr=0.05, momentum=0.9), "red"),
        ("Adam", lambda p: AdamManual(p, lr=0.01), "green"),
        ("AdamW", lambda p: AdamWManual(p, lr=0.01, weight_decay=0.01), "purple"),
    ]

    plt.figure(figsize=(10, 6))

    for name, optim_fn, color in optim_configs:
        torch.manual_seed(42)
        model = nn.Sequential(
            nn.Linear(10, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 2),
        )
        optimizer = optim_fn(model.parameters())
        criterion = nn.CrossEntropyLoss()
        losses = []

        for epoch in range(150):
            optimizer.zero_grad()
            logits = model(X)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())

        plt.plot(losses, color=color, linewidth=2, label=name)

    plt.xlabel("训练轮次")
    plt.ylabel("损失值")
    plt.title("不同优化器收敛速度对比")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("optimizer_comparison.png", dpi=100)
    print("优化器对比图已保存为 optimizer_comparison.png")
    plt.close()


def plot_scheduler_comparison():
    """
    对比不同学习率调度策略
    """
    plt.figure(figsize=(10, 6))

    total_epochs = 100

    # StepLR
    model = nn.Linear(10, 2)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=30, gamma=0.5)
    lrs = []
    for _ in range(total_epochs):
        sched.step()
        lrs.append(opt.param_groups[0]["lr"])
    plt.plot(lrs, linewidth=2, label="StepLR (γ=0.5, step=30)")

    # CosineAnnealingLR
    model = nn.Linear(10, 2)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_epochs)
    lrs = []
    for _ in range(total_epochs):
        sched.step()
        lrs.append(opt.param_groups[0]["lr"])
    plt.plot(lrs, linewidth=2, label="CosineAnnealingLR")

    # 预热 + 余弦退火
    model = nn.Linear(10, 2)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    sched = CosineAnnealingWithWarmup(opt, warmup_steps=10, total_steps=total_epochs)
    lrs = []
    for _ in range(total_epochs):
        sched.step()
        lrs.append(opt.param_groups[0]["lr"])
    plt.plot(lrs, linewidth=2, label="Warmup + Cosine")

    plt.xlabel("训练轮次")
    plt.ylabel("学习率")
    plt.title("学习率调度策略对比")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("scheduler_comparison.png", dpi=100)
    print("调度器对比图已保存为 scheduler_comparison.png")
    plt.close()


def plot_regularization_effect():
    """
    对比有无正则化的训练效果
    """
    torch.manual_seed(42)
    X = torch.randn(500, 20)
    y = (X[:, 0] + X[:, 1] > 0).long()

    configs = [
        ("无正则化", [], "blue"),
        ("Dropout(0.5)", [nn.Dropout(0.5)], "red"),
        ("BatchNorm", [nn.BatchNorm1d(64)], "green"),
        ("BN + Dropout", [nn.BatchNorm1d(64), nn.Dropout(0.3)], "purple"),
    ]

    plt.figure(figsize=(10, 6))

    for name, extra_layers, color in configs:
        torch.manual_seed(42)
        layers = [nn.Linear(20, 64)]
        if extra_layers and isinstance(extra_layers[0], nn.BatchNorm1d):
            layers.append(nn.BatchNorm1d(64))
        layers.append(nn.ReLU())
        if any(isinstance(l, nn.Dropout) for l in extra_layers):
            layers.append(nn.Dropout(0.5))
        layers.extend([nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 2)])

        model = nn.Sequential(*layers)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        criterion = nn.CrossEntropyLoss()
        losses = []

        for epoch in range(200):
            model.train()
            optimizer.zero_grad()
            logits = model(X)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())

        plt.plot(losses, linewidth=2, label=name, color=color)

    plt.xlabel("训练轮次")
    plt.ylabel("训练损失")
    plt.title("不同正则化方法的训练损失对比")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("regularization_effect.png", dpi=100)
    print("正则化效果图已保存为 regularization_effect.png")
    plt.close()


if __name__ == "__main__":
    plot_optimizer_comparison()
    plot_scheduler_comparison()
    plot_regularization_effect()