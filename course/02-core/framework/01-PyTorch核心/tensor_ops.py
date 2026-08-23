import torch
import numpy as np


def demo_tensor_creation():
    """演示 Tensor 的创建方式"""
    print("=" * 60)
    print("Tensor 创建方式")
    print("=" * 60)

    print("\n1. 从列表/数组创建:")
    t1 = torch.tensor([1, 2, 3])
    print(f"   torch.tensor([1,2,3]): {t1}")

    t2 = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    print(f"   2D tensor 形状: {t2.shape}")

    print("\n2. 从 NumPy 数组创建:")
    arr = np.array([1, 2, 3])
    t3 = torch.from_numpy(arr)
    print(f"   from_numpy: {t3}, 共享内存: {np.shares_memory(arr, t3.numpy())}")

    print("\n3. 常用初始化:")
    print(f"   zeros(2,3):   {torch.zeros(2, 3)}")
    print(f"   ones(2,3):    {torch.ones(2, 3)}")
    print(f"   randn(2,3):   {torch.randn(2, 3)}")
    print(f"   arange(0,6):  {torch.arange(0, 6)}")
    print(f"   linspace(0,1,5): {torch.linspace(0, 1, 5)}")

    print("\n4. 特殊初始化:")
    print(f"   eye(3):\n{torch.eye(3)}")
    print(f"   diag([1,2,3]): {torch.diag(torch.tensor([1.0, 2.0, 3.0]))}")


def demo_tensor_ops():
    """演示 Tensor 的常用操作"""
    print("\n" + "=" * 60)
    print("Tensor 常用操作")
    print("=" * 60)

    a = torch.arange(6).reshape(2, 3).float()
    b = torch.ones(3, 4)

    print(f"\na = {a}, shape={a.shape}")
    print(f"b = {b}, shape={b.shape}")

    # 矩阵乘法
    c = a @ b
    print(f"\na @ b = {c}, shape={c.shape}")

    # 广播
    print("\n广播机制:")
    x = torch.arange(3).reshape(3, 1)
    y = torch.arange(1, 5).reshape(1, 4)
    print(f"   x (3,1): {x.squeeze()}")
    print(f"   y (1,4): {y.squeeze()}")
    z = x + y
    print(f"   x + y (3,4):\n{z}")

    # 索引与切片
    print("\n索引与切片:")
    t = torch.arange(12).reshape(3, 4)
    print(f"   t:\n{t}")
    print(f"   t[0]: {t[0]}")
    print(f"   t[:, 1:3]:\n{t[:, 1:3]}")
    print(f"   t[0, -1]: {t[0, -1].item()}")

    # 维度操作
    print("\n维度操作:")
    v = torch.randn(2, 3, 4)
    print(f"   原形状: {v.shape}")
    print(f"   view(2,12): {v.view(2, 12).shape}")
    print(f"   permute(2,0,1): {v.permute(2, 0, 1).shape}")
    print(f"   unsqueeze(-1): {v.unsqueeze(-1).shape}")
    print(f"   squeeze(): {v.squeeze().shape}")


def demo_tensor_device():
    """演示 Tensor 的设备迁移"""
    print("\n" + "=" * 60)
    print("Tensor 设备迁移")
    print("=" * 60)

    t = torch.randn(3, 3)
    print(f"\n   原设备: {t.device}")

    # CPU 上操作
    t_cpu = t.cpu()
    print(f"   .cpu() 后设备: {t_cpu.device}")

    # 类型转换
    t_float64 = t.double()
    print(f"   .double() 后 dtype: {t_float64.dtype}")

    t_int64 = t.long()
    print(f"   .long() 后 dtype: {t_int64.dtype}")

    # 转换为 Python 标量
    scalar = torch.tensor(3.14)
    print(f"\n   tensor → float: {scalar.item():.2f}")
    print(f"   tensor → int:   {scalar.int().item()}")


def demo_inplace_ops():
    """演示 in-place 操作"""
    print("\n" + "=" * 60)
    print("In-place 操作")
    print("=" * 60)

    x = torch.tensor([1.0, 2.0, 3.0])
    print(f"\n   原张量: {x}")

    # 非 in-place
    y = x + 1
    print(f"   x + 1 (非 in-place): x={x}, y={y}")

    # in-place
    x.add_(1)
    print(f"   x.add_(1) (in-place): x={x}")

    x.mul_(2)
    print(f"   x.mul_(2) (in-place): x={x}")


if __name__ == "__main__":
    demo_tensor_creation()
    demo_tensor_ops()
    demo_tensor_device()
    demo_inplace_ops()