"""
03-分布式训练.py
================
本脚本演示：
1. DataParallel (DP) 的基本用法（需要多 GPU，单 GPU 环境会跳过）
2. 混合精度训练（autocast + GradScaler）
3. DistributedDataParallel (DDP) 的概念代码（需 torchrun 启动）
4. 在 CPU 上模拟"伪混合精度"前向以理解 autocast 行为

注意：
- 真正的 AMP 仅在 CUDA 设备上生效
- DDP 部分需要用 torchrun --nproc_per_node=N 启动
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


# ============================================================
# 模型定义
# ============================================================
class MLP(nn.Module):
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


# ============================================================
# 一、DataParallel 演示（需要 ≥2 GPU）
# ============================================================
def data_parallel_demo():
    print("=" * 60)
    print("一、DataParallel 演示")
    print("=" * 60)
    if torch.cuda.device_count() < 2:
        print(f"当前 GPU 数量: {torch.cuda.device_count()}，跳过 DP 多卡演示")
        print("（DP 需要至少 2 个 GPU 才能体现效果）")
        return

    model = MLP(20, 64, 2).cuda()
    model = nn.DataParallel(model)  # 一行代码包装
    x = torch.randn(64, 20).cuda()
    y = torch.randint(0, 2, (64,)).cuda()
    out = model(x)
    print(f"DataParallel 输出 shape: {out.shape}")


# ============================================================
# 二、混合精度训练（autocast + GradScaler）
# ============================================================
def amp_training_demo():
    print("\n" + "=" * 60)
    print("二、混合精度训练（AMP）")
    print("=" * 60)

    # 合成数据
    torch.manual_seed(0)
    X = torch.randn(500, 20)
    y = (X.sum(dim=1) > 0).long()
    loader = DataLoader(TensorDataset(X, y), batch_size=32, shuffle=True)

    use_cuda = torch.cuda.is_available()
    device = "cuda" if use_cuda else "cpu"
    model = MLP(20, 64, 2).to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.01)
    criterion = nn.CrossEntropyLoss()

    # GradScaler 仅在 CUDA 上启用
    scaler = torch.cuda.amp.GradScaler(enabled=use_cuda)

    epochs = 5
    for epoch in range(epochs):
        total = 0.0
        n = 0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            # autocast 包裹前向计算
            with torch.autocast(device_type=device, enabled=use_cuda):
                out = model(xb)
                loss = criterion(out, yb)
            # 反向：scaler.scale(loss).backward()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total += loss.item() * len(xb)
            n += len(xb)
        print(f"epoch {epoch+1} | loss={total/n:.4f}")

    print(f"\n说明: AMP 实际生效 = {use_cuda}（仅 CUDA 设备会真正使用 fp16）")


# ============================================================
# 三、DDP 概念代码（需 torchrun 启动）
# ============================================================
def ddp_example_code():
    """打印 DDP 启动模板代码（不实际运行，避免单进程环境报错）"""
    print("\n" + "=" * 60)
    print("三、DistributedDataParallel 启动模板")
    print("=" * 60)
    code = '''
# 文件: ddp_train.py
# 启动: torchrun --nproc_per_node=4 ddp_train.py

import os
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

def setup():
    dist.init_process_group(backend="nccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    return local_rank

def cleanup():
    dist.destroy_process_group()

def main():
    local_rank = setup()
    # 1. 模型：每进程一份，放到对应 GPU
    model = MLP(20, 64, 2).to(local_rank)
    model = DDP(model, device_ids=[local_rank])

    # 2. 数据：用 DistributedSampler 切分
    dataset = ToyDataset(1000, 20)
    sampler = DistributedSampler(dataset)
    loader = DataLoader(dataset, batch_size=32, sampler=sampler)

    # 3. 训练循环
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    for epoch in range(10):
        sampler.set_epoch(epoch)   # 关键：每 epoch 设置
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = F.cross_entropy(model(xb.to(local_rank)), yb.to(local_rank))
            loss.backward()        # DDP 自动 allreduce 梯度
            optimizer.step()
        # 仅主进程保存
        if local_rank == 0:
            torch.save(model.module.state_dict(), f"model_epoch{epoch}.pt")
    cleanup()

if __name__ == "__main__":
    main()
'''
    print(code)


# ============================================================
# 四、CPU 上模拟理解 autocast 行为
# ============================================================
def autocast_behavior_demo():
    print("\n" + "=" * 60)
    print("四、观察 autocast 对算子精度的影响（CPU 模拟）")
    print("=" * 60)
    # autocast 在 CPU 上可指定 dtype=bfloat16
    x = torch.randn(4, 8)
    w = torch.randn(8, 16)

    # 晋通 fp32 计算
    y_fp32 = x @ w
    print(f"普通 matmul 输出 dtype: {y_fp32.dtype}")

    # autocast bf16（CPU 支持）
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        y_bf16 = x @ w
    print(f"autocast(bf16) matmul 输出 dtype: {y_bf16.dtype}")

    # 误差很小
    diff = (y_fp32.float() - y_bf16.float()).abs().mean().item()
    print(f"bf16 vs fp32 平均绝对误差: {diff:.6f}")


# ============================================================
# 五、SyncBatchNorm 概念
# ============================================================
def sync_bn_concept():
    print("\n" + "=" * 60)
    print("五、SyncBatchNorm 概念说明")
    print("=" * 60)
    # 单进程下 SyncBatchNorm 退化为普通 BN，仅作演示
    bn = nn.BatchNorm1d(64)
    sync_bn = nn.SyncBatchNorm.convert_sync_batchnorm(bn, None) \
        if torch.cuda.device_count() >= 2 else bn
    print(f"转换后类型: {type(sync_bn).__name__}")
    print("（DDP 模式下 SyncBatchNorm 会跨进程同步 BN 统计量，等效于大 batch BN）")


if __name__ == "__main__":
    data_parallel_demo()
    amp_training_demo()
    ddp_example_code()
    autocast_behavior_demo()
    sync_bn_concept()
    print("\n全部演示完成。")
