"""端侧部署演示：TorchScript、模型大小对比、端侧框架概念。

本脚本演示：
1. torch.jit.trace：通过示例输入跟踪计算图
2. torch.jit.script：通过分析源码编译计算图（支持控制流）
3. TorchScript 模型保存与加载，对比模型大小
4. PyTorch / TorchScript / 量化模型的大小与输出对比
5. TFLite / NCNN 等端侧框架的概念说明

运行：python 03-端侧部署.py
"""

import os
import tempfile

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# 一、定义模型
# ============================================================

class EdgeModel(nn.Module):
    """适合端侧的小型模型（无控制流，可被 trace）。"""

    def __init__(self, in_dim=10, num_classes=3):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, 24)
        self.fc2 = nn.Linear(24, num_classes)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        return self.fc2(x)


class EdgeModelWithControl(nn.Module):
    """含控制流的模型（需用 script 才能完整保存控制流）。"""

    def __init__(self, in_dim=10, num_classes=3):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, 24)
        self.fc2 = nn.Linear(24, num_classes)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        # 控制流：根据输入范围选择不同路径
        if x.mean() > 0:
            x = x * 2  # 正向放大
        return self.fc2(x)


# ============================================================
# 二、TorchScript trace 与 script
# ============================================================

def demo_trace():
    """torch.jit.trace：用示例输入跟踪一次前向传播，生成静态图。"""
    print("=" * 60)
    print("一、torch.jit.trace（跟踪模式）")
    print("=" * 60)

    torch.manual_seed(0)
    model = EdgeModel()
    model.eval()

    # 示例输入
    example_input = torch.randn(1, 10)

    # trace：执行一次前向传播并记录算子
    traced_model = torch.jit.trace(model, example_input)

    # 验证输出一致性
    test_input = torch.randn(4, 10)
    with torch.no_grad():
        orig_out = model(test_input)
        traced_out = traced_model(test_input)

    diff = (orig_out - traced_out).abs().max().item()
    print(f"trace 后输出最大差异: {diff:.8f}")
    print("✅ trace 适合无控制流的模型，输出与原始模型一致")
    print(f"   traced_model 类型: {type(traced_model).__name__}")
    print()


def demo_script():
    """torch.jit.script：分析 Python 源码编译为 TorchScript，支持控制流。"""
    print("=" * 60)
    print("二、torch.jit.script（脚本模式）")
    print("=" * 60)

    torch.manual_seed(0)
    model = EdgeModelWithControl()
    model.eval()

    # script：直接编译模型定义（含 if 控制流）
    scripted_model = torch.jit.script(model)

    # 验证输出一致性（控制流被正确保留）
    test_input = torch.randn(4, 10)
    with torch.no_grad():
        orig_out = model(test_input)
        scripted_out = scripted_model(test_input)

    diff = (orig_out - scripted_out).abs().max().item()
    print(f"script 后输出最大差异: {diff:.8f}")
    print("✅ script 保留控制流，适合含 if/for 的模型")
    print(f"   scripted_model 类型: {type(scripted_model).__name__}")
    print()


# ============================================================
# 三、模型大小对比
# ============================================================

def get_file_size(path):
    """获取文件大小（字节）。"""
    return os.path.getsize(path)


def demo_size_comparison():
    """对比 PyTorch state_dict、TorchScript、量化模型的文件大小。"""
    print("=" * 60)
    print("三、模型大小对比")
    print("=" * 60)

    torch.manual_seed(0)
    model = EdgeModel()
    model.eval()

    tmpdir = tempfile.mkdtemp()

    # 1. 保存 PyTorch state_dict（仅权重）
    sd_path = os.path.join(tmpdir, "model_state_dict.pt")
    torch.save(model.state_dict(), sd_path)
    sd_size = get_file_size(sd_path)

    # 2. 保存完整 PyTorch 模型（含结构 + 权重，通过 pickle）
    full_path = os.path.join(tmpdir, "model_full.pt")
    torch.save(model, full_path)
    full_size = get_file_size(full_path)

    # 3. 保存 TorchScript 模型（自包含的序列化图）
    traced = torch.jit.trace(model, torch.randn(1, 10))
    ts_path = os.path.join(tmpdir, "model_traced.pt")
    traced.save(ts_path)
    ts_size = get_file_size(ts_path)

    # 4. 保存 scripted 模型
    scripted = torch.jit.script(model)
    sc_path = os.path.join(tmpdir, "model_scripted.pt")
    scripted.save(sc_path)
    sc_size = get_file_size(sc_path)

    # 5. 模拟 int8 量化后的模型大小（手动量化权重后保存）
    quant_model = EdgeModel()
    quant_model.eval()
    # 手动将权重模拟为 int8（实际应用 torch.ao.quantization）
    with torch.no_grad():
        for p in quant_model.parameters():
            scale = p.abs().max() / 127.0
            q = torch.round(p / scale).clamp(-127, 127)
            p.copy_(q.to(p.dtype) * scale)  # 存为 float 但值离散
    quant_path = os.path.join(tmpdir, "model_quant.pt")
    torch.save(quant_model.state_dict(), quant_path)
    quant_size = get_file_size(quant_path)

    print(f"模型参数量: {sum(p.numel() for p in model.parameters())}")
    print(f"{'格式':<25} {'大小(字节)':<15} {'说明'}")
    print(f"{'-'*60}")
    print(f"{'state_dict.pt':<25} {sd_size:<15} 仅权重（float32）")
    print(f"{'full_model.pt':<25} {full_size:<15} 完整模型（pickle）")
    print(f"{'traced.pt (TorchScript)':<25} {ts_size:<15} 跟踪图+权重")
    print(f"{'scripted.pt (TorchScript)':<25} {sc_size:<15} 脚本图+权重")
    print(f"{'quant.pt (模拟int8)':<25} {quant_size:<15} 离散化权重（仍float存储）")
    print()
    print("💡 说明：")
    print("  - TorchScript 模型自包含计算图，可在无 Python 环境的端侧加载")
    print("  - 真正的 int8 量化模型参数以 int8 存储，体积约为 float32 的 1/4")
    print("  - 端侧框架（TFLite/NCNN）有自己的模型格式，体积更紧凑")
    print()


# ============================================================
# 四、TorchScript 加载与推理
# ============================================================

def demo_load_and_infer():
    """保存 TorchScript 模型后，在无原始类定义的情况下加载推理。"""
    print("=" * 60)
    print("四、TorchScript 模型加载与推理")
    print("=" * 60)

    torch.manual_seed(0)
    model = EdgeModel()
    model.eval()

    tmpdir = tempfile.mkdtemp()
    ts_path = os.path.join(tmpdir, "edge_model.pt")

    # 导出 TorchScript
    scripted = torch.jit.script(model)
    scripted.save(ts_path)
    print(f"TorchScript 模型已保存: {ts_path}")

    # 加载时无需原始 EdgeModel 类定义
    # （实际端侧场景：C++ 用 torch::jit::load 加载）
    loaded = torch.jit.load(ts_path)
    loaded.eval()

    test_input = torch.randn(4, 10)
    with torch.no_grad():
        orig_out = model(test_input)
        loaded_out = loaded(test_input)

    diff = (orig_out - loaded_out).abs().max().item()
    print(f"加载后推理最大差异: {diff:.8f}")
    print("✅ TorchScript 模型可独立加载，不依赖原始 Python 类定义")
    print("   C++ 端可用 torch::jit::load() 加载，实现脱离 Python 的推理")
    print()


# ============================================================
# 五、端侧框架概念
# ============================================================

def print_edge_frameworks():
    """打印 TFLite / NCNN 等端侧框架的概念说明。"""
    print("=" * 60)
    print("五、端侧推理框架概览")
    print("=" * 60)
    print("""
【TFLite】（TensorFlow Lite）
  - Google 推出的移动端推理框架，面向 Android/iOS
  - 模型格式：.tflite（基于 FlatBuffers，加载快、体积小）
  - 转换流程：TF 模型 → TFLite Converter → .tflite
  - 支持 int8/float16 量化，支持 GPU delegate、NNAPI 加速
  - 适用：移动端、嵌入式设备

【NCNN】
  - 腾讯开源的移动端神经网络推理框架
  - 模型格式：.param（结构）+ .bin（权重）
  - 转换流程：ONNX/PyTorch → ncnn 转换工具 → .param + .bin
  - 针对 ARM CPU 深度优化（NEON 指令集），无第三方依赖
  - 适用：Android/iOS/嵌入式，尤其中文生态常用

【PyTorch Mobile】
  - 基于 TorchScript，PyTorch 官方移动端方案
  - 模型格式：.pt（TorchScript 序列化）
  - 支持 int8 量化，体积可缩减 4x
  - 适用：已用 PyTorch 训练、希望最少转换步骤的场景

【ONNX Runtime Mobile】
  - ONNX Runtime 的移动端版本
  - 按需打包算子，减小包体积
  - 跨平台：Android/iOS/嵌入式

端侧部署通用考量：
  - 模型体积：移动端 APK/IPA 对包大小敏感，需压缩
  - 推理延迟：移动端算力有限，常用 int8 量化 + 算子优化
  - 内存占用：峰值内存影响其他应用，需控制
  - 功耗：批量推理 + 低精度计算可降低功耗
""")
    print()


# ============================================================
# 主程序
# ============================================================

if __name__ == "__main__":
    print("端侧部署演示\n")

    demo_trace()
    demo_script()
    demo_size_comparison()
    demo_load_and_infer()
    print_edge_frameworks()

    print("=" * 60)
    print("总结:")
    print("  - torch.jit.trace 跟踪前向传播，适合无控制流模型")
    print("  - torch.jit.script 编译源码，支持 if/for 控制流")
    print("  - TorchScript 模型自包含，可脱离 Python 在 C++ 端加载推理")
    print("  - 端侧部署需考虑体积、延迟、内存、功耗，常用 int8 量化")
    print("=" * 60)
