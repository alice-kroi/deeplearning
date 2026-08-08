"""
03-优化器与正则化.py
====================
本脚本演示：
1. SGD / Momentum / Adam / AdamW 优化器对比
2. Dropout / BatchNorm / LayerNorm / 权重衰减 的正则化效果
3. 学习率调度器（StepLR / CosineAnnealingLR / OneCycleLR）
4. 完整训练流程：组合优化器、正则化、调度器
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader


# ============================================================
# 一、生成合成数据
# ============================================================
def make_data(n=400, in_dim=20, n_classes=2):
    """生成用于分类的合成数据"""
    torch.manual_seed(42)
    # 每类用不同均值的高斯分布生成
    centers = torch.tensor([[2.0] * in_dim, [-2.0] * in_dim])
    X = torch.cat([
        centers[0] + torch.randn(n // 2, in_dim),
        centers[1] + torch.randn(n // 2, in_dim),
    ])
    y = torch.cat([torch.zeros(n // 2), torch.ones(n // 2)]).long()
    idx = torch.randperm(n)
    return X[idx], y[idx]


# ============================================================
# 二、模型定义：对比是否使用正则化
# ============================================================
class PlainMLP(nn.Module):
    """无正则化"""

    def __init__(self, in_dim, hid, out_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hid),
            nn.ReLU(),
            nn.Linear(hid, hid),
            nn.ReLU(),
            nn.Linear(hid, out_dim),
        )

    def forward(self, x):
        return self.net(x)


class RegularizedMLP(nn.Module):
    """使用 BatchNorm + Dropout + LayerNorm"""

    def __init__(self, in_dim, hid, out_dim, p_drop=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hid),
            nn.BatchNorm1d(hid),       # BN: 跨样本归一化
            nn.ReLU(),
            nn.Dropout(p_drop),        # Dropout: 随机失活
            nn.LayerNorm(hid),         # LN: 跨特征归一化
            nn.Linear(hid, hid),
            nn.BatchNorm1d(hid),
            nn.ReLU(),
            nn.Dropout(p_drop),
            nn.Linear(hid, out_dim),
        )

    def forward(self, x):
        return self.net(x)


# ============================================================
# 三、训练函数（可配置优化器/调度器）
# ============================================================
def train(model, loader, optimizer, scheduler=None, epochs=30):
    model.train()
    for epoch in range(epochs):
        total_loss = 0.0
        for xb, yb in loader:
            optimizer.zero_grad()
            out = model(xb)
            loss = F.cross_entropy(out, yb)
            loss.backward()
            optimizer.step()
            # OneCycleLR 是 per-step 调度器
            if scheduler is not None and isinstance(
                scheduler, optim.lr_scheduler.OneCycleLR
            ):
                scheduler.step()
            total_loss += loss.item() * len(xb)
        # per-epoch 调度器
        if scheduler is not None and not isinstance(
            scheduler, optim.lr_scheduler.OneCycleLR
        ):
            scheduler.step()
        if (epoch + 1) % 10 == 0:
            print(f"  epoch {epoch+1:2d} | loss={total_loss/len(loader.dataset):.4f}")


def evaluate(model, X, y):
    model.eval()
    with torch.no_grad():
        pred = model(X).argmax(dim=1)
        return (pred == y).float().mean().item()


# ============================================================
# 四、四种优化器对比
# ============================================================
def optimizers_compare():
    print("=" * 60)
    print("一、四种优化器对比（同一数据集、同一模型）")
    print("=" * 60)
    X, y = make_data(400, 20, 2)
    dataset = TensorDataset(X, y)
    loader = DataLoader(dataset, batch_size=32, shuffle=True)

    def make_sgd_momentum(params, lr):
        return optim.SGD(params, lr=lr, momentum=0.9)

    configs = {
        "SGD":      {"optimizer": optim.SGD, "lr": 0.1},
        "Momentum": {"optimizer": make_sgd_momentum, "lr": 0.1},
        "Adam":     {"optimizer": optim.Adam, "lr": 0.01},
        "AdamW":    {"optimizer": optim.AdamW, "lr": 0.01, "weight_decay": 1e-3},
    }
    for name, cfg in configs.items():
        torch.manual_seed(0)
        model = PlainMLP(20, 64, 2)
        if "weight_decay" in cfg:
            opt = cfg["optimizer"](model.parameters(), lr=cfg["lr"],
                                   weight_decay=cfg["weight_decay"])
        else:
            opt = cfg["optimizer"](model.parameters(), lr=cfg["lr"])
        print(f"\n[{name}] lr={cfg['lr']}")
        train(model, loader, opt, epochs=20)
        acc = evaluate(model, X, y)
        print(f"  -> 训练集精度: {acc:.3f}")


# ============================================================
# 五、正则化效果对比
# ============================================================
def regularization_compare():
    print("\n" + "=" * 60)
    print("二、正则化对比：Plain vs Regularized")
    print("=" * 60)
    # 故意构造小训练集以观察过拟合
    X, y = make_data(80, 20, 2)
    loader = DataLoader(TensorDataset(X, y), batch_size=16, shuffle=True)

    for name, Model in [("PlainMLP", PlainMLP), ("RegularizedMLP", RegularizedMLP)]:
        torch.manual_seed(0)
        model = Model(20, 64, 2)
        opt = optim.Adam(model.parameters(), lr=0.01)
        print(f"\n[{name}]")
        train(model, loader, opt, epochs=30)
        acc = evaluate(model, X, y)
        print(f"  -> 训练集精度: {acc:.3f}")


# ============================================================
# 六、学习率调度器演示
# ============================================================
def scheduler_demo():
    print("\n" + "=" * 60)
    print("三、学习率调度器：StepLR / CosineAnnealingLR / OneCycleLR")
    print("=" * 60)
    X, y = make_data(300, 20, 2)
    loader = DataLoader(TensorDataset(X, y), batch_size=32, shuffle=True)

    # ----- StepLR -----
    torch.manual_seed(0)
    model = PlainMLP(20, 64, 2)
    opt = optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    sched = optim.lr_scheduler.StepLR(opt, step_size=10, gamma=0.5)
    print("\n[StepLR] 每 10 步衰减为 0.5 倍")
    train(model, loader, opt, sched, epochs=30)
    print(f"  -> 精度: {evaluate(model, X, y):.3f}")

    # ----- CosineAnnealingLR -----
    torch.manual_seed(0)
    model = PlainMLP(20, 64, 2)
    opt = optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=30)
    print("\n[CosineAnnealingLR] 30 步内余弦退火到 0")
    train(model, loader, opt, sched, epochs=30)
    print(f"  -> 精度: {evaluate(model, X, y):.3f}")

    # ----- OneCycleLR (per-step) -----
    torch.manual_seed(0)
    model = PlainMLP(20, 64, 2)
    opt = optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
    steps_per_epoch = len(loader)
    sched = optim.lr_scheduler.OneCycleLR(
        opt, max_lr=0.1, epochs=30, steps_per_epoch=steps_per_epoch
    )
    print("\n[OneCycleLR] 先升后降（per-step）")
    train(model, loader, opt, sched, epochs=30)
    print(f"  -> 精度: {evaluate(model, X, y):.3f}")


# ============================================================
# 七、完整训练流程：AdamW + BN + Dropout + Cosine
# ============================================================
def full_pipeline_demo():
    print("\n" + "=" * 60)
    print("四、完整流程：AdamW + BN/Dropout + Cosine 调度")
    print("=" * 60)
    X, y = make_data(500, 20, 2)
    n_split = int(0.8 * len(X))
    train_loader = DataLoader(
        TensorDataset(X[:n_split], y[:n_split]),
        batch_size=32, shuffle=True
    )
    X_test, y_test = X[n_split:], y[n_split:]

    torch.manual_seed(0)
    model = RegularizedMLP(20, 64, 2, p_drop=0.2)
    optimizer = optim.AdamW(model.parameters(), lr=1e-2, weight_decay=1e-3)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=40)

    for epoch in range(40):
        model.train()
        for xb, yb in train_loader:
            optimizer.zero_grad()
            loss = F.cross_entropy(model(xb), yb)
            loss.backward()
            optimizer.step()
        scheduler.step()
        if (epoch + 1) % 10 == 0:
            train_acc = evaluate(model, X[:n_split], y[:n_split])
            test_acc = evaluate(model, X_test, y_test)
            cur_lr = optimizer.param_groups[0]["lr"]
            print(f"epoch {epoch+1:2d} | lr={cur_lr:.5f} | "
                  f"train_acc={train_acc:.3f} | test_acc={test_acc:.3f}")


if __name__ == "__main__":
    optimizers_compare()
    regularization_compare()
    scheduler_demo()
    full_pipeline_demo()
    print("\n全部演示完成。")
