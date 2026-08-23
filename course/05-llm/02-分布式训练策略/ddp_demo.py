import torch
import torch.nn as nn
import torch.multiprocessing as mp
from typing import Optional


def ddp_single_step(model, optimizer, x, y):
    optimizer.zero_grad()
    logits = model(x)
    loss = nn.CrossEntropyLoss()(logits, y)
    loss.backward()
    optimizer.step()
    return loss.item()


def run_ddp_demo():
    print("=" * 60)
    print("DDP (DistributedDataParallel) 概念演示")
    print("=" * 60)

    torch.manual_seed(42)
    model = nn.Sequential(
        nn.Linear(10, 64), nn.ReLU(), nn.Linear(64, 3)
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)

    x = torch.randn(16, 10)
    y = torch.randint(0, 3, (16,))

    print("单 GPU 训练模拟:")
    for step in range(5):
        loss = ddp_single_step(model, optimizer, x, y)
        print(f"  Step {step}: loss={loss:.4f}")

    print("\nDDP 核心概念：")
    print("  1. 数据并行: 每个 GPU 处理不同的 batch 数据")
    print("  2. 梯度 AllReduce: 反向传播时同步梯度")
    print("  3. 参数共享: 所有 GPU 维护相同的模型副本")
    print("  4. 等效于大 batch 训练: batch_eff = batch_per_gpu × num_gpus")
    print("  5. 使用 torch.distributed.init_process_group 初始化")


if __name__ == "__main__":
    run_ddp_demo()