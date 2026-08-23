import torch
import torch.nn as nn


def show_deployment_concepts():
    print("=" * 60)
    print("端侧部署概念")
    print("=" * 60)

    print("""
端侧部署主要技术路线：

1. PyTorch Mobile
   - PyTorch 官方移动端框架
   - 支持 iOS (Objective-C++) 和 Android (Java/C++)
   - 使用 TorchScript 作为中间格式
   - 已在生产中广泛使用（Pinterest、Lyft 等）

2. TensorFlow Lite
   - Google 推出的轻量级 ML 框架
   - 支持 Android/iOS/嵌入式设备
   - 自带量化工具（训练后量化、全整数量化）
   - 生态成熟，模型 zoo 丰富

3. NCNN (Tencent)
   - 高性能神经网络推理框架
   - 极致优化的 ARM 汇编实现
   - 支持 C++/Java/Python 接口
   - 在移动端 CNN 推理速度领先

4. ONNX Runtime Mobile
   - ONNX Runtime 的移动优化版本
   - 统一的 ONNX 格式，跨平台部署
   - 支持 iOS/Android/Linux/Windows

5. CoreML (Apple)
   - Apple 专属 ML 框架
   - 与 iOS/macOS 系统深度集成
   - 支持 GPU/NPU 硬件加速
   - 仅限 Apple 生态

6. OpenVINO (Intel)
   - Intel 推出的开源工具包
   - 优化 Intel CPU/GPU/VPU 推理
   - 适合物联网和边缘设备
""")

    print("选择建议：")
    print("  - Android 为主: TFLite / NCNN / ONNX Runtime")
    print("  - iOS 为主: CoreML / PyTorch Mobile")
    print("  - 跨平台: ONNX Runtime / NCNN")
    print("  - Intel 硬件: OpenVINO")


def run_mobile_concepts_demo():
    show_deployment_concepts()

    print("\nPyTorch Mobile 示例代码：")
    print("""
# 导出 TorchScript
model.eval()
scripted = torch.jit.script(model)
scripted.save("model.pt")

# iOS 端 (Objective-C++)
#include <torch/script.h>
auto module = torch::jit::load("model.pt");
auto output = module.forward({input_tensor}).toTensor();

# Android 端 (Java)
Module module = Module.load("model.pt");
Tensor output = module.forward(IValue.from(inputTensor)).toTensor();
""")


if __name__ == "__main__":
    run_mobile_concepts_demo()