import torch
from torch.utils.data import Dataset, DataLoader


class VariableLengthDataset(Dataset):
    """
    变长序列数据集

    每个样本是不同长度的序列，用于演示自定义 collate_fn
    """

    def __init__(self, n_samples=100, max_len=10, seed=42):
        torch.manual_seed(seed)
        self.samples = []
        for _ in range(n_samples):
            length = torch.randint(3, max_len + 1, (1,)).item()
            seq = torch.randn(length, 5)
            label = torch.randint(0, 3, (1,)).item()
            self.samples.append((seq, label))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


def custom_collate_fn(batch):
    """
    自定义 collate_fn 处理变长序列

    对序列做 padding，返回:
        padded_seqs: (batch, max_len, feature_dim)
        labels: (batch,)
        lengths: (batch,) 真实长度
    """
    seqs = [item[0] for item in batch]
    labels = torch.tensor([item[1] for item in batch])
    lengths = torch.tensor([len(s) for s in seqs])

    max_len = max(lengths)
    feature_dim = seqs[0].shape[1]

    padded_seqs = torch.zeros(len(seqs), max_len, feature_dim)
    for i, seq in enumerate(seqs):
        padded_seqs[i, :len(seq)] = seq

    return padded_seqs, labels, lengths


def demonstrate_collate():
    """演示自定义 collate_fn"""
    print("=" * 60)
    print("自定义 DataLoader 与 collate_fn")
    print("=" * 60)

    dataset = VariableLengthDataset(n_samples=20, max_len=8)

    # 默认 collate（会报错，因为序列长度不同）
    print("\n1. 默认 collate_fn 尝试:")
    loader_default = DataLoader(dataset, batch_size=4, shuffle=False)
    try:
        batch = next(iter(loader_default))
        print(f"   成功: {batch}")
    except RuntimeError as e:
        print(f"   失败 (预期内): {e}")

    # 自定义 collate_fn
    print("\n2. 自定义 collate_fn:")
    loader_custom = DataLoader(
        dataset,
        batch_size=4,
        shuffle=False,
        collate_fn=custom_collate_fn,
    )

    for batch_idx, (padded, labels, lengths) in enumerate(loader_custom):
        print(f"   Batch {batch_idx}:")
        print(f"     padded shape: {padded.shape}")
        print(f"     labels: {labels}")
        print(f"     lengths: {lengths}")
        if batch_idx >= 2:
            break


if __name__ == "__main__":
    demonstrate_collate()