import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from custom_dataset import ToyDataset


class SimpleMLP(nn.Module):
    """简单 MLP 用于训练演示"""

    def __init__(self, in_dim=10, hid_dim=64, out_dim=2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hid_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hid_dim, hid_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hid_dim // 2, out_dim),
        )

    def forward(self, x):
        return self.net(x)


def train_one_epoch(model, loader, optimizer, criterion, device="cpu"):
    """
    训练一个 epoch

    返回:
        平均损失, 准确率
    """
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)

        optimizer.zero_grad()
        logits = model(xb)
        loss = criterion(logits, yb)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * xb.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == yb).sum().item()
        total += xb.size(0)

    return total_loss / total, correct / total


def evaluate(model, loader, criterion, device="cpu"):
    """
    在验证集上评估

    返回:
        平均损失, 准确率
    """
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb)
            loss = criterion(logits, yb)
            total_loss += loss.item() * xb.size(0)
            preds = logits.argmax(dim=1)
            correct += (preds == yb).sum().item()
            total += xb.size(0)

    return total_loss / total, correct / total


def complete_training():
    """
    完整训练流程演示

    包含: 训练循环、验证、学习率调度、早停
    """
    print("=" * 60)
    print("完整训练流程")
    print("=" * 60)

    device = "cpu"
    train_dataset = ToyDataset(n_samples=400, seed=42)
    val_dataset = ToyDataset(n_samples=100, seed=99)

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

    model = SimpleMLP(in_dim=10, hid_dim=64, out_dim=2).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)
    criterion = nn.CrossEntropyLoss()

    best_val_acc = 0.0
    patience = 10
    patience_counter = 0

    print("\n开始训练...")
    for epoch in range(50):
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        scheduler.step()

        current_lr = optimizer.param_groups[0]["lr"]

        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"Epoch {epoch+1:2d}/50 | "
                  f"训练损失: {train_loss:.4f}, 准确率: {train_acc:.4f} | "
                  f"验证损失: {val_loss:.4f}, 准确率: {val_acc:.4f} | "
                  f"LR: {current_lr:.6f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            best_state = model.state_dict().copy()
        else:
            patience_counter += 1

        if patience_counter >= patience:
            print(f"\n早停触发！在 epoch {epoch+1}")
            break

    print(f"\n最佳验证准确率: {best_val_acc:.4f}")


if __name__ == "__main__":
    complete_training()