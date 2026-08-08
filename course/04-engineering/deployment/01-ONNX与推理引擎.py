"""ONNX 导出与推理引擎对比演示。

本脚本演示：
1. 定义一个小型 PyTorch 模型并导出为 ONNX 格式（torch.onnx.export）
2. 用 onnxruntime 加载 ONNX 模型进行推理（需安装 onnxruntime）
3. 对比 PyTorch 与 ONNX 的输出一致性
4. 对比推理延迟

运行：python 01-ONNX与推理引擎.py
依赖：torch（必需），onnxruntime（可选，缺失会打印提示）
"""

import os
import time
import tempfile

import torch
import torch.nn as nn

# onnxruntime 是可选依赖，缺失时打印提示但不中断导出演示
try:
    import onnxruntime as ort
    HAS_ORT = True
except ImportError:
    HAS_ORT = False


# ============================================================
# 一、定义小型模型
# ============================================================

class TinyNet(nn.Module):
    """用于 ONNX 导出演示的小型分类网络。"""

    def __init__(self, in_dim=10, num_classes=3):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, 32)
        self.fc2 = nn.Linear(32, 16)
        self.fc3 = nn.Linear(16, num_classes)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        return self.fc3(x)


# ============================================================
# 二、导出 ONNX
# ============================================================

def export_onnx(model, dummy_input, onnx_path):
    """将 PyTorch 模型导出为 ONNX 文件。

    关键参数：
    - dummy_input：示例输入，用于跟踪计算图
    - opset_version：ONNX 算子集版本
    - dynamic_axes：指定哪些维度可变（如 batch）
    - input_names/output_names：输入输出节点名
    """
    common_kwargs = dict(
        export_params=True,        # 导出模型权重
        opset_version=14,          # 算子集版本
        do_constant_folding=True,  # 常量折叠优化
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={
            "input": {0: "batch_size"},   # batch 维可变
            "output": {0: "batch_size"},
        },
    )
    try:
        # PyTorch 2.x 默认可能使用 dynamo 导出器（需 onnxscript）
        torch.onnx.export(model, dummy_input, onnx_path, **common_kwargs)
    except (ModuleNotFoundError, ImportError) as e:
        # 回退到传统 TorchScript 导出器（dynamo=False），不依赖 onnxscript
        print(f"  ℹ️ 默认导出器不可用({e})，回退到传统导出器(dynamo=False)")
        torch.onnx.export(model, dummy_input, onnx_path, dynamo=False, **common_kwargs)
    file_size = os.path.getsize(onnx_path)
    print(f"✅ ONNX 导出成功: {onnx_path}")
    print(f"   文件大小: {file_size} 字节 ({file_size/1024:.2f} KB)")
    return onnx_path


# ============================================================
# 三、ONNX 推理与对比
# ============================================================

def compare_outputs(torch_model, onnx_path, test_input):
    """对比 PyTorch 与 ONNX Runtime 的输出。"""
    print("\n--- 输出对比 ---")

    # PyTorch 推理
    torch_model.eval()
    with torch.no_grad():
        torch_out = torch_model(test_input)
    print(f"PyTorch 输出形状: {torch_out.shape}")
    print(f"PyTorch 输出[0]: {torch_out[0]}")

    if not HAS_ORT:
        print("\n⚠️ 未安装 onnxruntime，跳过 ONNX 推理对比。")
        print("   安装命令: pip install onnxruntime")
        return

    # ONNX Runtime 推理
    # 创建会话（指定 CPU 提供者）
    sess_options = ort.SessionOptions()
    session = ort.InferenceSession(onnx_path, sess_options, providers=["CPUExecutionProvider"])

    # 获取输入输出名
    input_name = session.get_inputs()[0].name
    print(f"ONNX 输入名: {input_name}")

    # ONNX Runtime 接收 numpy 数组
    import numpy as np
    np_input = test_input.numpy()
    onnx_out = session.run(None, {input_name: np_input})[0]
    onnx_out_tensor = torch.from_numpy(onnx_out)
    print(f"ONNX 输出形状: {onnx_out_tensor.shape}")
    print(f"ONNX 输出[0]: {onnx_out_tensor[0]}")

    # 一致性检查
    diff = (torch_out - onnx_out_tensor).abs()
    print(f"\n最大绝对差异: {diff.max().item():.8f}")
    print(f"平均绝对差异: {diff.mean().item():.8f}")
    if diff.max().item() < 1e-4:
        print("✅ PyTorch 与 ONNX 输出一致（差异 < 1e-4）")
    else:
        print("⚠️ 输出存在差异，可能由算子实现精度导致")


def benchmark(torch_model, onnx_path, test_input, n_runs=100):
    """简单延迟对比。"""
    print("\n--- 延迟对比 ---")
    torch_model.eval()

    # PyTorch 预热 + 计时
    with torch.no_grad():
        for _ in range(10):
            torch_model(test_input)
        t0 = time.perf_counter()
        for _ in range(n_runs):
            torch_model(test_input)
        torch_time = (time.perf_counter() - t0) / n_runs * 1000
    print(f"PyTorch 平均延迟: {torch_time:.4f} ms ({n_runs} 次)")

    if HAS_ORT:
        import numpy as np
        session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        input_name = session.get_inputs()[0].name
        np_input = test_input.numpy()
        for _ in range(10):
            session.run(None, {input_name: np_input})
        t0 = time.perf_counter()
        for _ in range(n_runs):
            session.run(None, {input_name: np_input})
        onnx_time = (time.perf_counter() - t0) / n_runs * 1000
        print(f"ONNX Runtime 平均延迟: {onnx_time:.4f} ms ({n_runs} 次)")
        print(f"加速比: {torch_time / onnx_time:.2f}x")


# ============================================================
# 主程序
# ============================================================

def main():
    print("ONNX 导出与推理引擎演示\n")

    torch.manual_seed(0)
    model = TinyNet(in_dim=10, num_classes=3)
    model.eval()

    # 检查依赖
    print(f"onnxruntime 可用: {HAS_ORT}")
    if HAS_ORT:
        print(f"onnxruntime 版本: {ort.__version__}")
    print()

    # 示例输入
    dummy_input = torch.randn(1, 10)
    test_input = torch.randn(4, 10)

    # 1. 导出 ONNX（这部分必须能运行）
    print("=" * 60)
    print("一、导出 ONNX 模型")
    print("=" * 60)
    onnx_path = os.path.join(tempfile.gettempdir(), "tiny_net.onnx")
    export_onnx(model, dummy_input, onnx_path)

    # 2. 对比输出
    print("\n" + "=" * 60)
    print("二、PyTorch vs ONNX 输出对比")
    print("=" * 60)
    compare_outputs(model, onnx_path, test_input)

    # 3. 延迟对比
    print("\n" + "=" * 60)
    print("三、推理延迟对比")
    print("=" * 60)
    benchmark(model, onnx_path, test_input, n_runs=100)

    # 4. 动态 batch 验证
    print("\n" + "=" * 60)
    print("四、动态 batch 验证")
    print("=" * 60)
    print("导出时设置了 dynamic_axes，ONNX 模型应支持可变 batch。")
    if HAS_ORT:
        import numpy as np
        session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        input_name = session.get_inputs()[0].name
        for bs in [1, 8, 16]:
            x = torch.randn(bs, 10)
            out = session.run(None, {input_name: x.numpy()})[0]
            print(f"  batch={bs} → 输出形状 {out.shape}")
    else:
        print("  （需安装 onnxruntime 验证动态 batch）")

    print("\n" + "=" * 60)
    print("总结:")
    print("  - torch.onnx.export 将 PyTorch 计算图导出为 ONNX 中间格式")
    print("  - ONNX 是跨框架标准，可被 onnxruntime/TensorRT 等推理引擎加载")
    print("  - 推理引擎常做图优化（常量折叠、算子融合），延迟可能优于直接 PyTorch")
    print("  - dynamic_axes 让模型支持可变 batch 维度")
    print("=" * 60)


if __name__ == "__main__":
    main()
