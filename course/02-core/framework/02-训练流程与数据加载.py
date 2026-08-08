"""
02-训练流程与数据加载.py
========================
本脚本演示：
1. 自定义 Dataset 与 DataLoader 的使用
2. 完整训练循环：训练 + 验证 + checkpoint 保存
3. 模型保存与加载（state_dict 方式）
4. 自定义 collate_fn 处理变长序列
5. 断点恢复训练
"""

import os
import tempfile
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader


# ============================================================
# 一、自定义 Dataset
# ============================================================
class ToyDataset(Dataset):
    """合成二分类数据集"""

    def __init__(self, n=200, in_dim=10):
        torch.manual_seed(42)
        self.X = torch.randn(n, in_dim)
        # 标签：特征之和 > 0 为正类
        self.y = (self.X.sum(dim=1) > 0).long()

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def dataset_demo():
    print("=" * 60)
    print("一、自定义 Dataset 与 DataLoader")
    print("=" * 60)
    ds = ToyDataset(200, 10)
    print(f"数据集大小: {len(ds)}")
    x0, y0 = ds[0]
    print(f"单个样本: X.shape={x0.shape}, y={y0.item()}")

    loader = DataLoader(ds, batch_size=32, shuffle=True, num_workers=0)
    xb, yb = next(iter(loader))
    print(f"一个 batch: xb.shape={xb.shape}, yb.shape={yb.shape}")
    print(f"标签分布: 正类 {yb.sum().item()} / 负类 {(yb == 0).sum().item()}")


# ============================================================
# 二、模型定义
# ============================================================
class MLP(nn.Module):
    def __init__(self, in_dim, hid, out_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hid),
            nn.ReLU(),
            nn.Linear(hid, out_dim),
        )

    def forward(self, x):
        return self.net(x)


# ============================================================
# 三、完整训练循环：训练 + 验证 + checkpoint
# ============================================================
def train_one_epoch(model, loader, optimizer, criterion):
    model.train()
    total = 0.0
    n = 0
    for xb, yb in loader:
        optimizer.zero_grad()
        out = model(xb)
        loss = criterion(out, yb)
        loss.backward()
        optimizer.step()
        total += loss.item() * len(xb)
        n += len(xb)
    return total / n


def evaluate(model, loader):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for xb, yb in loader:
            pred = model(xb).argmax(dim=1)
            correct += (pred == yb).sum().item()
            total += len(yb)
    return correct / total


def full_training_demo():
    print("\n" + "=" * 60)
    print("二、完整训练流程（含验证与 checkpoint）")
    print("=" * 60)

    # 划分训练/验证集
    train_ds = ToyDataset(400, 10)
    val_ds = ToyDataset(100, 10)
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=32)

    model = MLP(10, 32, 2)
    optimizer = optim.Adam(model.parameters(), lr=0.01)
    criterion = nn.CrossEntropyLoss()

    best_acc = 0.0
    workdir = tempfile.mkdtemp()
    best_path = os.path.join(workdir, "best_model.pt")

    for epoch in range(15):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion)
        val_acc = evaluate(model, val_loader)
        if val_acc > best_acc:
            best_acc = val_acc
            # 仅保存最优模型
            torch.save(model.state_dict(), best_path)
        if (epoch + 1) % 5 == 0:
            print(f"epoch {epoch+1:2d} | train_loss={train_loss:.4f} | "
                  f"val_acc={val_acc:.3f} | best={best_acc:.3f}")

    print(f"\n最优验证精度: {best_acc:.3f}")
    print(f"最优模型已保存到: {best_path}")
    return best_path


# ============================================================
# 四、模型加载与验证
# ============================================================
def load_model_demo(best_path):
    print("\n" + "=" * 60)
    print("三、加载保存的模型")
    print("=" * 60)
    # 必须先实例化同结构模型，再加载参数
    model = MLP(10, 32, 2)
    model.load_state_dict(torch.load(best_path))
    model.eval()

    val_ds = ToyDataset(100, 10)
    val_loader = DataLoader(val_ds, batch_size=32)
    acc = evaluate(model, val_loader)
    print(f"加载后模型在验证集上的精度: {acc:.3f}")


# ============================================================
# 五、自定义 collate_fn（处理变长序列）
# ============================================================
class SeqDataset(Dataset):
    """每个样本是变长的一维序列"""

    def __init__(self, n=50):
        torch.manual_seed(0)
        self.seqs = [torch.randn(torch.randint(3, 8, (1,)).item()) for _ in range(n)]
        self.labels = torch.randint(0, 2, (n,))

    def __len__(self):
        return len(self.seqs)

    def __getitem__(self, idx):
        return self.seqs[idx], self.labels[idx]


def collate_pad(batch):
    """将变长序列 padding 到 batch 内最大长度"""
    seqs, labels = zip(*batch)
    lengths = torch.tensor([len(s) for s in seqs])
    max_len = max(lengths)
    padded = torch.zeros(len(seqs), max_len)
    for i, s in enumerate(seqs):
        padded[i, :len(s)] = s
    return padded, lengths, torch.tensor(labels)


def collate_fn_demo():
    print("\n" + "=" * 60)
    print("四、自定义 collate_fn 处理变长序列")
    print("=" * 60)
    ds = SeqDataset(20)
    loader = DataLoader(ds, batch_size=4, collate_fn=collate_pad)
    padded, lengths, labels = next(iter(loader))
    print(f"padding 后 batch shape: {padded.shape}")
    print(f"各样本原始长度: {lengths.tolist()}")
    print(f"标签: {labels.tolist()}")


# ============================================================
# 六、断点恢复训练
# ============================================================
def checkpoint_resume_demo():
    print("\n" + "=" * 60)
    print("五、断点恢复训练")
    print("=" * 60)
    workdir = tempfile.mkdtemp()
    ckpt_path = os.path.join(workdir, "ckpt.pt")

    # 模拟训练 3 个 epoch 后中断
    train_ds = ToyDataset(200, 10)
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
    model = MLP(10, 32, 2)
    optimizer = optim.Adam(model.parameters(), lr=0.01)
    criterion = nn.CrossEntropyLoss()

    print("[阶段1] 训练 3 epoch 后保存 checkpoint")
    for epoch in range(3):
        loss = train_one_epoch(model, train_loader, optimizer, criterion)
        print(f"  epoch {epoch+1} | loss={loss:.4f}")

    # 保存 checkpoint（含 epoch、model、optimizer）
    torch.save({
        "epoch": 3,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
    }, ckpt_path)

    # 模拟重启：从 checkpoint 恢复并继续训练
    print("\n[阶段2] 从 checkpoint 恢复并继续训练")
    model2 = MLP(10, 32, 2)
    optimizer2 = optim.Adam(model2.parameters(), lr=0.01)
    ckpt = torch.load(ckpt_path)
    model2.load_state_dict(ckpt["model_state"])
    optimizer2.load_state_dict(ckpt["optimizer_state"])
    start_epoch = ckpt["epoch"]
    print(f"  从 epoch {start_epoch + 1} 继续训练")

    for epoch in range(start_epoch, start_epoch + 3):
        loss = train_one_epoch(model2, train_loader, optimizer2, criterion)
        print(f"  epoch {epoch+1} | loss={loss:.4f}")


if __name__ == "__main__":
    dataset_demo()
    best_path = full_training_demo()
    load_model_demo(best_path)
    collate_fn_demo()
    checkpoint_resume_demo()
    print("\n全部演示完成。")
