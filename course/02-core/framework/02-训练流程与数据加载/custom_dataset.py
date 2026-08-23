import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader


class ToyDataset(Dataset):
    """
    合成二分类数据集

    特征为随机正态分布，标签由线性可分规则生成
    """

    def __init__(self, n_samples=500, in_dim=10, seed=42):
        torch.manual_seed(seed)
        self.X = torch.randn(n_samples, in_dim)
        self.y = (self.X.sum(dim=1) > 0).long()

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


class RegressionDataset(Dataset):
    """
    合成回归数据集

    标签为特征的二次函数
    """

    def __init__(self, n_samples=300, in_dim=5, seed=42):
        torch.manual_seed(seed)
        self.X = torch.randn(n_samples, in_dim)
        self.y = (self.X ** 2).sum(dim=1, keepdim=True) + self.X.sum(dim=1, keepdim=True) * 0.5

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def create_dataloaders(batch_size=32, num_workers=0):
    """
    创建训练和验证 DataLoader

    返回:
        train_loader, val_loader
    """
    train_dataset = ToyDataset(n_samples=400, seed=42)
    val_dataset = ToyDataset(n_samples=100, seed=99)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        drop_last=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    return train_loader, val_loader


def demo_dataloader():
    """演示 DataLoader 的使用"""
    print("=" * 60)
    print("Dataset 与 DataLoader 演示")
    print("=" * 60)

    dataset = ToyDataset(n_samples=100)
    print(f"\n数据集大小: {len(dataset)}")

    x, y = dataset[0]
    print(f"单样本: x.shape={x.shape}, y={y}")

    loader = DataLoader(dataset, batch_size=16, shuffle=True)

    for batch_idx, (xb, yb) in enumerate(loader):
        print(f"  Batch {batch_idx}: x.shape={xb.shape}, y.shape={yb.shape}")
        if batch_idx >= 2:
            break


if __name__ == "__main__":
    demo_dataloader()