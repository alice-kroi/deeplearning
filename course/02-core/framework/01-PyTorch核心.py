"""
01-PyTorch核心.py
==================
本脚本演示：
1. Tensor 的创建、索引、广播、设备迁移
2. Autograd 动态计算图、requires_grad、no_grad、detach
3. nn.Module 的子模块组织与参数管理
4. nn.Parameter 与 register_buffer 的区别
5. Hook 机制用于调试
"""

import torch
import torch.nn as nn


# ============================================================
# 一、Tensor 基础操作
# ============================================================
def tensor_basics():
    print("=" * 60)
    print("一、Tensor 基础操作")
    print("=" * 60)

    # 创建
    a = torch.arange(12).reshape(3, 4).float()
    b = torch.zeros(2, 3)
    c = torch.randn(2, 3)  # 标准正态
    print(f"a.shape={a.shape}, dtype={a.dtype}, device={a.device}")
    print(f"a =\n{a}")

    # 索引与切片
    print(f"a[1, 2] = {a[1, 2].item()}")
    print(f"a[:, -1] = {a[:, -1]}")

    # 广播： (3,1,2) + (2,2) -> (3,2,2)
    x = torch.arange(6).reshape(3, 1, 2).float()
    y = torch.ones(2, 2)
    z = x + y
    print(f"广播: {x.shape} + {y.shape} -> {z.shape}")

    # 设备迁移（如果有 GPU）
    if torch.cuda.is_available():
        a_gpu = a.cuda()
        print(f"已迁移到 GPU: {a_gpu.device}")
    else:
        print("当前无 GPU，使用 CPU")


# ============================================================
# 二、Autograd 动态计算图
# ============================================================
def autograd_demo():
    print("\n" + "=" * 60)
    print("二、Autograd 动态计算图")
    print("=" * 60)

    x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
    # 前向：自动构建计算图
    y = x * 2 + 1           # y = 2x + 1
    z = y.pow(2).sum()      # z = sum(y^2)
    print(f"x = {x}")
    print(f"y = 2x+1 = {y.detach()}")
    print(f"z = sum(y^2) = {z.item()}")
    print(f"y.grad_fn = {y.grad_fn}")
    print(f"z.grad_fn = {z.grad_fn}")

    # 反向：自动填充 x.grad
    z.backward()
    # dz/dx = dz/dy * dy/dx = 2y * 2 = 4(2x+1)
    print(f"dz/dx (autograd) = {x.grad}")
    print(f"dz/dx (手算)     = {(4 * (2 * x.detach() + 1)).tolist()}")

    # no_grad：临时关闭梯度追踪（推理时常用）
    with torch.no_grad():
        y2 = x * 5
    print(f"no_grad 下 y2.requires_grad = {y2.requires_grad}")

    # detach：返回脱离计算图的副本
    y_det = y.detach()
    print(f"y.detach().requires_grad = {y_det.requires_grad}")


# ============================================================
# 三、nn.Module 子模块与参数管理
# ============================================================
class MLP(nn.Module):
    """演示子模块注册"""

    def __init__(self, in_dim, hid_dim, out_dim):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hid_dim)
        self.bn = nn.BatchNorm1d(hid_dim)
        self.fc2 = nn.Linear(hid_dim, out_dim)
        self.act = nn.ReLU()

    def forward(self, x):
        h = self.act(self.bn(self.fc1(x)))
        return self.fc2(h)


def module_demo():
    print("\n" + "=" * 60)
    print("三、nn.Module 参数管理")
    print("=" * 60)
    model = MLP(20, 64, 2)
    print(model)

    # 列出所有参数
    print("\n所有 Parameter:")
    for name, p in model.named_parameters():
        print(f"  {name}: {tuple(p.shape)}")

    # 列出所有 buffer
    print("\n所有 Buffer:")
    for name, b in model.named_buffers():
        print(f"  {name}: {tuple(b.shape)}")

    # state_dict 同时包含参数和 buffer
    print(f"\nstate_dict 键: {list(model.state_dict().keys())}")

    # train / eval 模式影响 BN/Dropout
    print(f"\n训练模式: model.training = {model.training}")
    model.eval()
    print(f"评估模式: model.training = {model.training}")
    model.train()


# ============================================================
# 四、自定义带 Parameter 与 Buffer 的层
# ============================================================
class MyNorm(nn.Module):
    """简易的归一化层：演示 Parameter 与 Buffer"""

    def __init__(self, dim, eps=1e-5, momentum=0.1):
        super().__init__()
        self.eps = eps
        self.momentum = momentum
        self.gamma = nn.Parameter(torch.ones(dim))    # 可学习缩放
        self.beta = nn.Parameter(torch.zeros(dim))    # 可学习偏移
        self.register_buffer("running_mean", torch.zeros(dim))  # 非学习状态
        self.register_buffer("running_var", torch.ones(dim))

    def forward(self, x):
        if self.training:
            # 训练时使用 batch 统计量并更新 running 统计量
            mean = x.mean(dim=0)
            var = x.var(dim=0, unbiased=False)
            with torch.no_grad():
                self.running_mean.mul_(1 - self.momentum).add_(self.momentum * mean)
                self.running_var.mul_(1 - self.momentum).add_(self.momentum * var)
        else:
            # 评估时使用累积统计量
            mean = self.running_mean
            var = self.running_var
        x_hat = (x - mean) / torch.sqrt(var + self.eps)
        return self.gamma * x_hat + self.beta


def custom_layer_demo():
    print("\n" + "=" * 60)
    print("四、自定义 Parameter + Buffer 层")
    print("=" * 60)
    layer = MyNorm(4)
    print("初始参数:")
    for name, p in layer.named_parameters():
        print(f"  {name}: {p.tolist()}")
    print("初始 buffer:")
    for name, b in layer.named_buffers():
        print(f"  {name}: {b.tolist()}")

    # 训练模式下前向会更新 running 统计量
    x = torch.randn(8, 4) * 3 + 2
    layer.train()
    out = layer(x)
    print(f"\n前向后 running_mean: {layer.running_mean.tolist()}")
    print(f"前向后 running_var:  {layer.running_var.tolist()}")
    print(f"输出均值≈0: {out.mean(dim=0).tolist()}")


# ============================================================
# 五、Hook 调试
# ============================================================
def hook_demo():
    print("\n" + "=" * 60)
    print("五、Hook 调试：监控每层输出统计")
    print("=" * 60)
    model = MLP(20, 64, 2)
    stats = {}

    def make_hook(name):
        def hook(module, inp, out):
            stats[name] = (out.mean().item(), out.std().item())
        return hook

    # 注册前向 hook
    handles = []
    for name, module in model.named_modules():
        if name:  # 跳过顶层
            handles.append(module.register_forward_hook(make_hook(name)))

    x = torch.randn(16, 20)
    model(x)
    print(f"{'层':<10} {'输出均值':<12} {'输出标准差':<12}")
    for name, (m, s) in stats.items():
        print(f"{name:<10} {m:<12.4f} {s:<12.4f}")

    # 清理 hook
    for h in handles:
        h.remove()


if __name__ == "__main__":
    tensor_basics()
    autograd_demo()
    module_demo()
    custom_layer_demo()
    hook_demo()
    print("\n全部演示完成。")
