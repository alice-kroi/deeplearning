import torch
import torch.nn as nn
import torch.optim as optim
from optimizers import SGDManual, MomentumSGD, AdamManual, AdamWManual
from regularizers import Dropout, BatchNormManual, LayerNormManual, weight_decay
from schedulers import CosineAnnealingWithWarmup


def demo_optimizers():
    """演示各种优化器的使用"""
    print("=" * 60)
    print("【演示1】优化器使用")
    print("=" * 60)

    torch.manual_seed(42)
    X = torch.randn(100, 5)
    y = (X.sum(dim=1) > 0).long()

    optimizers_to_test = [
        ("SGD", lambda p: SGDManual(p, lr=0.1)),
        ("Momentum", lambda p: MomentumSGD(p, lr=0.05, momentum=0.9)),
        ("Adam", lambda p: AdamManual(p, lr=0.01)),
        ("AdamW", lambda p: AdamWManual(p, lr=0.01, weight_decay=0.01)),
    ]

    for name, optim_fn in optimizers_to_test:
        torch.manual_seed(42)
        model = nn.Sequential(nn.Linear(5, 16), nn.ReLU(), nn.Linear(16, 2))
        optimizer = optim_fn(model.parameters())
        criterion = nn.CrossEntropyLoss()

        for epoch in range(50):
            optimizer.zero_grad()
            logits = model(X)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

        with torch.no_grad():
            preds = logits.argmax(dim=1)
            acc = (preds == y).float().mean().item()
            print(f"  {name:<10}: 最终损失={loss.item():.4f}, 准确率={acc:.4f}")


def demo_regularizers():
    """演示各种正则化技术"""
    print("\n" + "=" * 60)
    print("【演示2】正则化技术")
    print("=" * 60)

    # Dropout
    print("\n  Dropout (p=0.5):")
    dropout = Dropout(p=0.5)
    x = torch.ones(1000, 10)
    dropout.train()
    out = dropout(x)
    survival_rate = (out != 0).float().mean().item()
    print(f"    训练模式存活率: {survival_rate:.4f} (期望值: 0.5)")

    dropout.eval()
    out_eval = dropout(x)
    print(f"    推理模式存活率: {(out_eval != 0).float().mean().item():.4f} (期望值: 1.0)")

    # BatchNorm
    print("\n  BatchNorm:")
    bn = BatchNormManual(64)
    bn.train()
    x = torch.randn(32, 64) * 10 + 5
    out = bn(x)
    print(f"    输入均值: {x.mean(dim=0).mean():.4f}")
    print(f"    输出均值: {out.mean(dim=0).mean():.4f}")
    print(f"    输出方差: {out.var(dim=0, unbiased=False).mean():.4f}")

    # LayerNorm
    print("\n  LayerNorm:")
    ln = LayerNormManual(64)
    out = ln(x)
    print(f"    输出均值: {out.mean(dim=-1).mean():.4f}")
    print(f"    输出方差: {out.var(dim=-1, unbiased=False).mean():.4f}")

    # 权重衰减
    print("\n  权重衰减 (λ=0.01):")
    model = nn.Sequential(nn.Linear(10, 5), nn.ReLU(), nn.Linear(5, 2))
    l2 = weight_decay(model, 0.01)
    print(f"    L2 正则项: {l2.item():.6f}")


def demo_schedulers():
    """演示学习率调度器"""
    print("\n" + "=" * 60)
    print("【演示3】学习率调度器")
    print("=" * 60)

    model = nn.Linear(10, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

    scheduler = CosineAnnealingWithWarmup(optimizer, warmup_steps=5, total_steps=30)

    print("\n  预热 + 余弦退火调度:")
    for epoch in range(30):
        scheduler.step()
        lr = optimizer.param_groups[0]["lr"]
        if epoch % 5 == 0 or epoch == 29:
            print(f"    Epoch {epoch:2d}: lr = {lr:.6f}")


def demo_combined_training():
    """综合演示：优化器 + 正则化 + 调度器"""
    print("\n" + "=" * 60)
    print("【演示4】综合训练流程")
    print("=" * 60)

    torch.manual_seed(42)
    X = torch.randn(200, 10)
    y = (X[:, 0] + X[:, 1] > 0).long()

    model = nn.Sequential(
        nn.Linear(10, 64),
        nn.BatchNorm1d(64),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(64, 32),
        nn.BatchNorm1d(32),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(32, 2),
    )

    optimizer = optim.AdamW(model.parameters(), lr=0.01, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=50)
    criterion = nn.CrossEntropyLoss()

    print("\n  综合训练 (AdamW + BN + Dropout + Cosine):")
    for epoch in range(50):
        model.train()
        optimizer.zero_grad()
        logits = model(X)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        scheduler.step()

        if (epoch + 1) % 10 == 0:
            model.eval()
            with torch.no_grad():
                logits = model(X)
                preds = logits.argmax(dim=1)
                acc = (preds == y).float().mean().item()
                lr = optimizer.param_groups[0]["lr"]
                print(f"    Epoch {epoch+1:2d}: loss={loss.item():.4f}, acc={acc:.4f}, lr={lr:.6f}")


if __name__ == "__main__":
    demo_optimizers()
    demo_regularizers()
    demo_schedulers()
    demo_combined_training()