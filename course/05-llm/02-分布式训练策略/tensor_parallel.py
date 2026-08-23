import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class ColumnParallelLinear(nn.Module):
    def __init__(self, in_features: int, out_features: int, num_partitions: int = 2):
        super().__init__()
        self.num_partitions = num_partitions
        self.out_per_partition = out_features // num_partitions
        self.weight = nn.Parameter(torch.randn(self.out_per_partition, in_features) * 0.02)
        self.bias = nn.Parameter(torch.zeros(self.out_per_partition))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight, self.bias)


class RowParallelLinear(nn.Module):
    def __init__(self, in_features: int, out_features: int, num_partitions: int = 2):
        super().__init__()
        self.num_partitions = num_partitions
        self.in_per_partition = in_features // num_partitions
        self.weight = nn.Parameter(torch.randn(out_features, self.in_per_partition) * 0.02)
        self.bias = nn.Parameter(torch.zeros(out_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight, self.bias)


def run_tensor_parallel_demo():
    print("=" * 60)
    print("张量并行演示")
    print("=" * 60)

    torch.manual_seed(42)
    in_feat, out_feat = 256, 128
    num_partitions = 2

    col = ColumnParallelLinear(in_feat, out_feat, num_partitions)
    row = RowParallelLinear(in_feat, out_feat, num_partitions)

    x = torch.randn(4, in_feat)
    col_out = col(x)
    row_out = row(x)

    print(f"列并行: 输入 {x.shape} → 输出 {col_out.shape}")
    print(f"行并行: 输入 {x.shape} → 输出 {row_out.shape}")

    total_params = sum(p.numel() for p in col.parameters()) + sum(p.numel() for p in row.parameters())
    print(f"总参数量: {total_params}")

    print("\n张量并行核心思想：")
    print("  1. 列并行: 按输出维度切分，每个 GPU 计算部分输出")
    print("  2. 行并行: 按输入维度切分，需要 AllReduce 同步")
    print("  3. 适用于超大单层（如 MLP 的 FFN 层）")
    print("  4. 与流水线并行结合实现 3D 并行")


if __name__ == "__main__":
    run_tensor_parallel_demo()