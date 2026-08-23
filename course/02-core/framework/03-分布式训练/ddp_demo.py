import torch
import torch.nn as nn
import torch.multiprocessing as mp
import os


class SimpleModel(nn.Module):
    """简单模型用于 DDP 演示"""

    def __init__(self, in_dim=10, hid_dim=64, out_dim=2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hid_dim),
            nn.ReLU(),
            nn.Linear(hid_dim, out_dim),
        )

    def forward(self, x):
        return self.net(x)


def ddp_worker(rank, world_size):
    """
    DDP 工作函数

    每个进程独立运行，通过 DistributedDataParallel 同步梯度
    """
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP
    from torch.utils.data.distributed import DistributedSampler

    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "29500"

    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)

    torch.manual_seed(42 + rank)

    # 创建模型并包装为 DDP
    model = SimpleModel(in_dim=10, hid_dim=32, out_dim=2)
    ddp_model = DDP(model)

    # 创建分布式数据采样器
    dataset = torch.utils.data.TensorDataset(
        torch.randn(200, 10),
        torch.randint(0, 2, (200,)),
    )
    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank)
    loader = torch.utils.data.DataLoader(dataset, batch_size=16, sampler=sampler)

    optimizer = torch.optim.Adam(ddp_model.parameters(), lr=0.01)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(5):
        sampler.set_epoch(epoch)
        ddp_model.train()

        for xb, yb in loader:
            optimizer.zero_grad()
            logits = ddp_model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

        if rank == 0:
            print(f"  Epoch {epoch+1}: loss={loss.item():.4f} (rank={rank})")

    dist.destroy_process_group()

    if rank == 0:
        print("DDP 训练完成")


def demo_ddp():
    """
    演示 DDP 的基本使用

    使用 CPU + gloo backend，在单机多进程上模拟
    Windows 平台不支持 gloo backend，会优雅降级
    """
    print("=" * 60)
    print("DDP (DistributedDataParallel) 演示")
    print("=" * 60)

    world_size = min(2, mp.cpu_count())

    print(f"\n启动 {world_size} 个进程进行 DDP 训练...")
    print(f"  注意: 使用 gloo backend (CPU)，nccl 仅适用于 GPU\n")

    try:
        mp.spawn(ddp_worker, args=(world_size,), nprocs=world_size, join=True)
    except Exception as e:
        print(f"  DDP 启动失败: {e}")
        print("  Windows 平台不支持 gloo backend，DDP 需要在 Linux 上运行")
        print("  以下展示 DDP 的核心概念和代码结构...")
        _demo_ddp_concepts()


def _demo_ddp_concepts():
    """在无法运行 DDP 时展示核心概念"""
    print("\n  DDP 核心概念:")
    print("  1. 每个进程独立加载数据 (DistributedSampler)")
    print("  2. 模型副本分布在不同进程上")
    print("  3. 反向传播时自动平均梯度 (AllReduce)")
    print("  4. 每个进程独立进行优化器步进")

    model = SimpleModel(in_dim=10, hid_dim=32, out_dim=2)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"\n  模型参数量: {total_params}")
    print(f"  单卡训练 vs DDP: 梯度计算逻辑相同，数据分片不同")
    print(f"  DDP 的核心优势: 数据并行 + 梯度同步")

    x = torch.randn(4, 10)
    logits = model(x)
    print(f"\n  前向传播示例: input={x.shape}, output={logits.shape}")


def demo_data_parallel():
    """演示 nn.DataParallel 的基本使用"""
    print("\n" + "=" * 60)
    print("DataParallel 演示")
    print("=" * 60)

    model = SimpleModel()
    print(f"\n  原始模型: {next(model.parameters()).device}")

    # 检查是否有可用 GPU
    if torch.cuda.device_count() >= 1:
        print(f"  可用 GPU 数量: {torch.cuda.device_count()}")
        model = nn.DataParallel(model)
        print(f"  DataParallel 包装完成")
    else:
        print("  未检测到 GPU，DataParallel 演示跳过")
        print("  （DataParallel 需要 CUDA 支持）")


if __name__ == "__main__":
    demo_ddp()
    demo_data_parallel()