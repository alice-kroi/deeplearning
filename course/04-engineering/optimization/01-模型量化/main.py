import torch
import torch.nn as nn
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from quantization import (
    symmetric_quantize_int8,
    asymmetric_quantize_uint8,
    dequantize,
    per_channel_quantize,
    measure_model_size,
    quantize_model_ptq,
    convert_to_quantized_model,
)
from gptq import gptq_quantize, run_gptq_demo
from awq import awq_quantize_weight, run_awq_demo
from smoothquant import smoothquant_weights, run_smoothquant_demo


class TinyMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(10, 32)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(32, 2)

    def forward(self, x):
        return self.fc2(self.relu(self.fc1(x)))


def demo_basic_quantization():
    print("=" * 60)
    print("一、基础 INT8 对称量化演示")
    print("=" * 60)

    torch.manual_seed(42)
    tensor = torch.randn(100, 50) * 0.5

    q, scale = symmetric_quantize_int8(tensor)
    restored = dequantize(q, scale)
    error = (tensor - restored).abs()

    print(f"原始张量形状: {tensor.shape}")
    print(f"量化缩放因子: {scale:.6f}")
    print(f"最大量化误差: {error.max().item():.6f}")
    print(f"平均量化误差: {error.mean().item():.6f}")

    print("\n非对称量化演示：")
    q_u, scale_u, zp = asymmetric_quantize_uint8(tensor)
    restored_u = dequantize(q_u, scale_u, zp)
    error_u = (tensor - restored_u).abs()
    print(f"非对称量化缩放因子: {scale_u:.6f}, 零点: {zp}")
    print(f"非对称最大误差: {error_u.max().item():.6f}")

    print("\n逐通道量化演示：")
    weight = torch.randn(8, 16) * 0.1
    q_w, scales = per_channel_quantize(weight)
    print(f"权重形状: {weight.shape}, 通道数: {weight.shape[0]}")
    print(f"各通道缩放因子: {scales.tolist()}")


def demo_model_quantization():
    print("\n" + "=" * 60)
    print("二、模型量化与对比")
    print("=" * 60)

    model = TinyMLP()
    model.eval()

    dummy_input = torch.randn(8, 10)
    with torch.no_grad():
        orig_out = model(dummy_input)

    size_info = measure_model_size(model)
    print(f"模型参数统计:")
    for k, v in size_info.items():
        print(f"  {k}: {v}")

    q_model = quantize_model_ptq(model)
    with torch.no_grad():
        q_out = q_model(dummy_input)

    mse = nn.MSELoss()(orig_out, q_out).item()
    print(f"\n量化前后输出 MSE: {mse:.8f}")

    print('\n注意：此处的 MSE 是"伪量化"误差（量化后立即反量化），')
    print("实际推理时使用 int8 运算，误差取决于硬件实现。")


def main():
    print("=" * 60)
    print("课程：模型量化 —— 代码演示")
    print("=" * 60)

    demo_basic_quantization()
    demo_model_quantization()

    print("\n" + "=" * 60)
    print("三、高级量化算法演示")
    print("=" * 60)
    run_gptq_demo()
    print()
    run_awq_demo()
    print()
    run_smoothquant_demo()

    print("\n" + "=" * 60)
    print("总结")
    print("=" * 60)
    print("""
本课程演示了模型量化的核心技术：
1. 基础量化：对称/非对称 INT8 量化、逐通道量化
2. PTQ：训练后量化，简单快速，无需重新训练
3. GPTQ：基于 Hessian 的精准 4-bit 量化
4. AWQ：感知激活的权重量化，分组缩放
5. SmoothQuant：将激活离群值平滑到权重上
""")


if __name__ == "__main__":
    main()