---
title: "PyTorch核心"
module: "framework"
stage: "core"
difficulty: "进阶"
duration: "3小时"
prerequisites: ["神经网络基础", "Python基础", "张量运算"]
learning_objectives:
  - "熟练使用 torch.Tensor 的常用操作（创建、索引、广播、设备迁移）"
  - "理解 autograd 动态计算图与 requires_grad/grad_fn 的工作机制"
  - "掌握 nn.Module 的子模块组织、参数管理与 hook 机制"
  - "能够使用 nn.Parameter / register_buffer 管理模型状态"
status: "未开始"
created_at: "2026-08-08"
---

# PyTorch核心

> 难度：进阶 | 时长：3小时 | 状态：未开始

## 学习目标

完成本课程后，你将能够：
1. 熟练使用 `torch.Tensor` 完成常见数值计算、索引、广播
2. 解释 autograd 动态计算图的构建与释放，使用 `requires_grad`、`detach`、`no_grad`
3. 通过继承 `nn.Module` 组织网络子模块，理解参数注册与遍历
4. 使用 `register_buffer`、`nn.Parameter`、hook 完成模型状态管理与调试

## 前置知识

- 神经网络与反向传播
- Python 面向对象编程
- NumPy 基础操作

---

## 一、概念讲解

### 1.1 Tensor

`torch.Tensor` 是 PyTorch 的核心数据结构，类似于 NumPy 的 `ndarray`，但额外支持 GPU 加速与自动求导。常用属性：

- `dtype`：数据类型（`float32`、`int64` 等）
- `device`：所在设备（`cpu` 或 `cuda:0`）
- `shape`：形状
- `requires_grad`：是否需要求导
- `grad_fn`：反向传播时调用的函数

### 1.2 Autograd

PyTorch 采用**动态计算图**：每次前向传播都会即时构建计算图，反向传播后立即释放。这让控制流（if、for）可以自然融入网络。

- `requires_grad=True`：让张量参与求导
- `x.grad`：反向后存放梯度
- `with torch.no_grad()`：临时关闭梯度追踪，常用于推理或参数手动更新
- `x.detach()`：返回一个脱离计算图的副本

### 1.3 nn.Module

`nn.Module` 是所有神经网络层的基类。其核心功能：

1. **子模块注册**：在 `__init__` 中将 `nn.Linear` 等赋值给 `self.xxx`，自动注册。
2. **参数管理**：`self.parameters()` 返回所有可学习参数。
3. **Hook**：`register_forward_hook`、`register_backward_hook` 可在前后向插入自定义逻辑，便于调试。
4. **模式切换**：`train()` / `eval()` 影响 Dropout、BatchNorm 等层的行为。

### 1.4 Parameter 与 Buffer

- `nn.Parameter`：特殊的 Tensor，被自动注册为可学习参数，会出现在 `parameters()` 中。
- `register_buffer`：注册非学习状态（如 BN 的滑动均值），会随 `state_dict` 保存但不会被优化器更新。

---

## 二、数学原理

Tensor 运算遵循**广播规则（broadcasting）**，与 NumPy 一致：

1. 从右向左对齐维度。
2. 某维度为 1 时扩展为对方对应维度大小。
3. 维度不足时在前面补 1。

例如 $A$ 形状 $(3, 1, 5)$，$B$ 形状 $(2, 5)$，相加时：
- $B$ 对齐为 $(1, 2, 5)$
- 广播后 $A \to (3, 2, 5)$，$B \to (3, 2, 5)$

autograd 的核心是**雅可比-向量积（JVP）**：给定输出 $y = f(x)$ 和上游梯度 $v = \frac{\partial L}{\partial y}$，autograd 计算 $\frac{\partial L}{\partial x} = v^T J_f(x)$。每个算子定义自己的 JVP（局部梯度），通过链式法则合成。

---

## 三、代码实现

完整代码见 `01-PyTorch核心.py`。关键片段：

```python
import torch
import torch.nn as nn

# Tensor 创建与广播
a = torch.arange(6).reshape(3, 1, 2).float()
b = torch.ones(2, 2)
c = a + b  # 广播为 (3, 2, 2)
print(c.shape)  # torch.Size([3, 2, 2])

# nn.Module + Parameter + Buffer
class MyLayer(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(dim, dim))  # 可学习参数
        self.register_buffer("running_mean", torch.zeros(dim))  # 非学习状态

    def forward(self, x):
        return x @ self.weight

layer = MyLayer(4)
print(list(layer.named_parameters()))   # 仅含 weight
print(list(layer.named_buffers()))      # 仅含 running_mean
```

**代码讲解**：
- `named_parameters()` 只返回 `Parameter`；`named_buffers()` 返回 `register_buffer` 注册的张量。
- `state_dict()` 同时包含参数和 buffer，便于保存加载。

---

## 四、可视化说明

```
nn.Module 组织结构示例：

  MLP (nn.Module)
  ├── fc1: Linear(20, 64)        <- 注册为子模块
  │     ├── weight: Parameter (64, 20)
  │     └── bias:   Parameter (64,)
  ├── bn:  BatchNorm1d(64)
  │     ├── weight: Parameter (64,)
  │     ├── bias:   Parameter (64,)
  │     ├── running_mean: Buffer (64,)   <- 非学习状态
  │     └── running_var:  Buffer (64,)
  └── fc2: Linear(64, 2)

parameters()  → [fc1.weight, fc1.bias, bn.weight, bn.bias, fc2.weight, fc2.bias]
buffers()     → [bn.running_mean, bn.running_var]
state_dict()  → 上述两者的合并
```

```
动态计算图（每次前向重建）：

  x (requires_grad=True)
   ↓ (linear1)
  h = relu(W1 x + b1)
   ↓ (linear2)
  y = W2 h + b2
   ↓ (loss)
  L = MSE(y, target)

  loss.backward() 后，计算图释放，参数 .grad 被填充
```

---

## 五、常见问题与陷阱

1. **设备不一致**：模型在 GPU 但输入在 CPU 会报错，应统一用 `.to(device)`。
2. **detach 误用**：把需要梯度回传的张量 detach 后梯度截断，强化学习/对抗训练中常见。
3. **in-place 操作**：对参与求导的张量做 in-place 修改会破坏计算图，autograd 会报错。
4. **忘记 zero_grad**：梯度默认累加，每个 batch 开始必须 `optimizer.zero_grad()`。
5. **ModuleList vs Sequential**：`ModuleList` 不会自动定义 forward 顺序，需手动调用；`Sequential` 按注册顺序自动连接。
6. **register_buffer 漏用**：把非学习张量直接赋值给 `self.xxx` 不会进入 `state_dict`，加载时丢失。

---

## 六、实践练习

1. **Tensor 操作练习**（🟢入门）：用 `torch` 实现 softmax、手动 batch matrix multiplication，对比 `torch.bmm` 的结果。
2. **自定义带 Buffer 的层**（🟡进阶）：实现一个简易 BatchNorm 层，使用 `register_buffer` 保存 `running_mean` / `running_var`，并在 forward 中区分 train/eval。
3. **Hook 调试**（🔴高级）：在一个 5 层 MLP 上注册 forward hook，提取每一层输出的均值和方差，分析哪一层可能梯度消失。

---

## 七、小结

本节核心要点：
- `torch.Tensor` 是 PyTorch 的核心数据结构，支持广播、GPU 加速与自动求导。
- autograd 使用动态计算图，通过 JVP 和链式法则自动求导。
- `nn.Module` 提供子模块注册、参数管理、模式切换等核心能力。
- `nn.Parameter` 用于可学习参数，`register_buffer` 用于非学习但需保存的状态。

---

## 八、扩展阅读

- 📖 **文档**：[PyTorch Tensor Tutorial](https://pytorch.org/tutorials/beginner/basics/tensorqs_tutorial.html)
- 📖 **文档**：[Autograd Mechanics](https://pytorch.org/docs/stable/notes/autograd.html)
- 📖 **文档**：[nn.Module API](https://pytorch.org/docs/stable/generated/torch.nn.Module.html)
- 📄 **博客**：[PyTorch Internals (Zachary DeVito)](http://blog.ezyang.com/2019/05/pytorch-internals/) - 深入 PyTorch 内部实现
- ➡️ **下一节**：[训练流程与数据加载](./02-训练流程与数据加载.md)
