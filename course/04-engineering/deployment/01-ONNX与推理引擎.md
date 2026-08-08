---
title: "ONNX与推理引擎"
module: "deployment"
stage: "engineering"
difficulty: "进阶"
duration: "2小时"
prerequisites: ["PyTorch基础", "模型训练与评估", "命令行基础"]
learning_objectives:
  - "理解 ONNX 作为模型中间表示的作用与优势"
  - "使用 torch.onnx.export 将 PyTorch 模型导出为 ONNX 格式"
  - "使用 onnxruntime 加载 ONNX 模型并进行推理"
  - "对比 PyTorch 与 ONNX 推理的输出一致性与延迟"
status: "未开始"
created_at: "2026-08-08"
---

# ONNX与推理引擎

> 难度：进阶 | 时长：2小时 | 状态：未开始

## 学习目标

完成本课程后，你将能够：
1. 解释 ONNX 的定位与作用，说明它为何能跨框架、跨平台
2. 使用 `torch.onnx.export` 将 PyTorch 模型导出为 ONNX 文件，并设置动态 batch 维度
3. 使用 `onnxruntime` 加载 ONNX 模型完成推理
4. 对比 PyTorch 与 ONNX 推理引擎的输出一致性与延迟差异

## 前置知识

- PyTorch 模型定义与前向传播
- 模型训练与评估流程
- 基本的命令行操作

---

## 一、概念讲解

### 1.1 什么是 ONNX

**ONNX（Open Neural Network Exchange）** 是一种开放的模型中间表示格式。它定义了一套标准化的算子集合和计算图描述规范，使得不同框架训练的模型可以转换为统一的 ONNX 格式，再由各种推理引擎加载执行。

```
训练框架                ONNX 中间格式           推理引擎
PyTorch  ──┐                              ┌── ONNX Runtime
TensorFlow ─┼──→  .onnx 文件  ──→         ├── TensorRT
JAX       ──┘                              ├── OpenVINO
                                            └── CoreML
```

ONNX 的核心价值是**解耦训练与推理**：用 PyTorch 训练，用 ONNX Runtime 或 TensorRT 推理，各取所长。

### 1.2 推理引擎

**推理引擎（Inference Engine）** 是专门为推理优化的运行时，相比训练框架做了大量优化：

- **图优化**：常量折叠、算子融合（如 Conv+BN+ReLU 融合为单个算子）、死代码消除
- **内核优化**：针对硬件选择最优实现（如 AVX512、CUDA Tensor Core）
- **内存优化**：复用中间张量内存，减少峰值占用

常见的推理引擎有 ONNX Runtime（通用）、TensorRT（NVIDIA GPU 专用）、OpenVINO（Intel CPU 专用）等。

### 1.3 导出流程

PyTorch 导出 ONNX 的核心是**计算图跟踪（Tracing）**：给定一个示例输入，PyTorch 执行一次前向传播并记录所有算子，构建静态计算图。因此，含控制流（if/for）的模型需要特殊处理（使用 `torch.jit.script` 或 `torch.onnx.dynamo_export`）。

---

## 二、数学原理

ONNX 本身不涉及新的数学原理，但推理引擎的优化涉及一些数学变换。

### 算子融合

以 Conv + BatchNorm + ReLU 为例，推理时 BN 可被折叠进 Conv 权重：

$$
\mu_{\text{BN}}(x) = \gamma \cdot \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} + \beta
$$

推理阶段 BN 的 $\mu, \sigma^2, \gamma, \beta$ 均为常数，可等价合并为新的 Conv 权重 $W'$ 与偏置 $b'$：

$$
W' = W \cdot \frac{\gamma}{\sqrt{\sigma^2 + \epsilon}}, \quad b' = b \cdot \frac{\gamma}{\sqrt{\sigma^2 + \epsilon}} + \left(\beta - \frac{\gamma \mu}{\sqrt{\sigma^2 + \epsilon}}\right)
$$

这样 BN 层在推理时被消除，减少了计算与访存。ReLU 等逐元素算子也可直接融合到后续内核的 epilogue 中。

---

## 三、代码实现

完整代码见 `01-ONNX与推理引擎.py`。关键片段如下。

**导出 ONNX**：

```python
import torch

# 模型需 eval 模式（影响 BN/Dropout 行为）
model.eval()
dummy_input = torch.randn(1, 10)

torch.onnx.export(
    model,
    dummy_input,
    "model.onnx",
    export_params=True,        # 导出权重
    opset_version=14,          # 算子集版本
    do_constant_folding=True,  # 常量折叠优化
    input_names=["input"],
    output_names=["output"],
    dynamic_axes={             # 支持 batch 维可变
        "input": {0: "batch_size"},
        "output": {0: "batch_size"},
    },
)
```

**ONNX Runtime 推理**：

```python
import onnxruntime as ort
import numpy as np

# 创建推理会话
session = ort.InferenceSession("model.onnx", providers=["CPUExecutionProvider"])
input_name = session.get_inputs()[0].name

# 推理（ONNX Runtime 接收 numpy 数组）
output = session.run(None, {input_name: np_input})[0]
```

**代码讲解**：
- `eval()`：导出前必须切到 eval 模式，否则 BN 用当前 batch 统计量、Dropout 仍生效，导出的图不正确。
- `dummy_input`：用于跟踪计算图的示例输入，shape 决定默认输入维度。
- `dynamic_axes`：声明第 0 维（batch）可变，使导出的模型支持不同 batch size。
- `providers`：指定执行后端，`CPUExecutionProvider` 为通用 CPU 后端。

---

## 四、可视化说明

```
ONNX 导出与推理流程：

  PyTorch 模型 (.pt)
       │
       │ torch.onnx.export (tracing)
       │   - 执行一次前向传播
       │   - 记录算子序列
       │   - 常量折叠 + 图优化
       ▼
  ONNX 文件 (.onnx)  ← 跨平台中间表示
       │
       │ onnxruntime.InferenceSession
       │   - 加载计算图
       │   - 算子融合（Conv+BN+ReLU）
       │   - 内核自动调优
       ▼
  优化后的执行计划
       │
       ▼
  推理输出 (numpy array)

输出一致性检查：
  PyTorch 输出: [0.12, -0.34, 0.56]   ─┐
                                        ├─ 最大差异 < 1e-4 → 一致
  ONNX    输出: [0.12, -0.34, 0.56]   ─┘
```

---

## 五、常见问题与陷阱

1. **导出时未切 eval 模式**：若模型含 BN 或 Dropout，训练模式导出的 ONNX 与推理行为不一致。导出前必须 `model.eval()`。
2. **控制流导致跟踪失败**：`torch.onnx.export` 用 tracing 记录图，if/for 等控制流会被固定为某条路径。含动态控制流的模型应改用 `torch.jit.script` 或 `torch.onnx.dynamo_export`（基于 TorchDynamo）。
3. **算子不被 ONNX 支持**：某些自定义算子或新算子不在 ONNX 标准算子集中，导出会报错。需自定义 ONNX 算子或降低 opset 版本要求。
4. **动态维度设置遗漏**：若不设置 `dynamic_axes`，导出的模型输入维度固定，只能用导出时的 batch size 推理。

---

## 六、实践练习

1. **导出不同模型**（🟢入门）：将一个两层 CNN 模型导出为 ONNX，检查文件大小，并用 `onnx` 库的 `checker.check_model` 验证模型合法性。
2. **动态 batch 验证**（🟡进阶）：导出时设置 dynamic_axes，分别用 batch=1、8、32 推理，验证输出形状正确且结果一致。
3. **算子融合分析**（🔴高级）：用 `onnxruntime` 的 `SessionOptions.graph_optimization_level` 设置不同优化等级，对比 ORT_ALL 与 DISABLE_ALL 的延迟差异，分析优化收益。

---

## 七、小结

本节核心要点：
- ONNX 是跨框架的模型中间表示，解耦训练与推理
- `torch.onnx.export` 通过 tracing 将 PyTorch 模型导出为 ONNX，需设 `dynamic_axes` 支持可变 batch
- 推理引擎（如 ONNX Runtime）做算子融合、内核优化等，可加速推理
- 导出前必须 `model.eval()`，控制流模型需用 script 模式

---

## 八、扩展阅读

- 📖 **文档**：[ONNX 官方文档](https://onnx.ai/) - 算子规范与模型格式
- 📖 **文档**：[PyTorch ONNX 导出](https://pytorch.org/docs/stable/onnx.html) - 官方导出 API
- 🔗 **资源**：[ONNX Runtime 性能调优](https://onnxruntime.ai/docs/performance/) - 推理引擎优化指南
- ➡️ **下一节**：[模型服务化](./02-模型服务化.md)
