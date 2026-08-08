"""模型量化演示：训练后量化(PTQ)、量化感知训练(QAT)、手动INT8量化模拟。

本脚本演示：
1. 手动模拟INT8对称量化（始终可运行，展示量化原理）
2. 使用 torch.ao.quantization 进行训练后量化(PTQ)
3. 使用 torch.ao.quantization 进行量化感知训练(QAT)概念演示
4. 量化前后模型大小与输出精度对比

运行：python 01-模型量化.py
"""

import os
import math
import torch
import torch.nn as nn

# ============================================================
# 一、手动模拟 INT8 对称量化（核心原理，不依赖量化后端）
# ============================================================

def symmetric_quantize_int8(tensor: torch.Tensor):
    """对称量化：将 float32 张量映射到 int8 范围 [-127, 127]。

    量化公式：q = round(x / scale)，其中 scale = max(|x|) / 127
    反量化：  x_hat = q * scale
    """
    # 计算缩放因子（对称量化用绝对值最大值）
    abs_max = tensor.abs().max()
    if abs_max == 0:
        return torch.zeros_like(tensor, dtype=torch.int8), 1.0
    scale = abs_max / 127.0
    # 量化：缩放后四舍五入并截断到 int8 范围
    q = torch.round(tensor / scale).clamp(-127, 127).to(torch.int8)
    return q, scale.item()


def dequantize(q: torch.Tensor, scale: float) -> torch.Tensor:
    """反量化：把 int8 张量还原为 float32。"""
    return q.to(torch.float32) * scale


def demo_manual_quantization():
    """演示手动 INT8 量化与反量化的精度损失。"""
    print("=" * 60)
    print("一、手动 INT8 对称量化演示")
    print("=" * 60)

    torch.manual_seed(42)
    # 模拟一个权重张量（正负值都有）
    w = torch.randn(4, 4) * 0.1
    print(f"原始权重（float32）:\n{w}")
    print(f"原始 dtype: {w.dtype}")

    # 量化
    q, scale = symmetric_quantize_int8(w)
    print(f"\n缩放因子 scale = {scale:.6f}")
    print(f"量化后（int8）:\n{q}")
    print(f"量化后 dtype: {q.dtype}")

    # 反量化
    w_hat = dequantize(q, scale)
    print(f"\n反量化后（float32）:\n{w_hat}")

    # 量化误差
    err = (w - w_hat).abs()
    print(f"\n量化误差（绝对值）:\n{err}")
    print(f"最大绝对误差: {err.max().item():.6f}")
    print(f"平均绝对误差: {err.mean().item():.6f}")

    # 内存占用对比
    print(f"\n内存占用：float32={w.numel()*4} 字节, int8={q.numel()*1} 字节, 压缩比=4x")
    print()


# ============================================================
# 二、定义用于量化的小模型
# ============================================================

class TinyMLP(nn.Module):
    """带 QuantStub/DeQuantStub 的简单 MLP，支持 eager 模式量化。"""

    def __init__(self, in_dim=10, hid_dim=32, out_dim=2):
        super().__init__()
        # QuantStub/DeQuantStub：在 eager 模式量化中标记量化起点与终点
        self.quant = torch.ao.quantization.QuantStub()
        self.dequant = torch.ao.quantization.DeQuantStub()
        self.fc1 = nn.Linear(in_dim, hid_dim)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hid_dim, out_dim)

    def forward(self, x):
        x = self.quant(x)
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        x = self.dequant(x)
        return x


def get_model_size_mb(model: nn.Module) -> float:
    """估算模型参数占用内存（MB）。"""
    total_bytes = 0
    for p in model.parameters():
        # float32=4字节, int8=1字节
        elem_size = p.element_size()
        total_bytes += p.numel() * elem_size
    return total_bytes / (1024 * 1024)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


# ============================================================
# 三、训练后量化（PTQ）
# ============================================================

def demo_ptq():
    """训练后量化：训练好的模型直接量化，用校准数据确定激活范围。"""
    print("=" * 60)
    print("二、训练后量化（PTQ）演示")
    print("=" * 60)

    torch.manual_seed(0)
    model = TinyMLP()
    model.eval()

    # 准备校准数据（模拟训练数据分布）
    calib_data = torch.randn(32, 10)

    # 备份原始模型用于对比
    float_model = TinyMLP()
    float_model.load_state_dict(model.state_dict())
    float_model.eval()

    # 取一个固定输入对比输出
    test_input = torch.randn(4, 10)
    with torch.no_grad():
        float_out = float_model(test_input)

    try:
        # 设置量化配置：fbgemm 适用于 x86 CPU
        model.qconfig = torch.ao.quantization.get_default_qconfig("fbgemm")
        print(f"量化配置: {model.qconfig}")

        # 插入观测器（prepare）
        torch.ao.quantization.prepare(model, inplace=True)

        # 用校准数据前向传播，让观测器统计激活的 min/max
        with torch.no_grad():
            for _ in range(5):
                model(calib_data)

        # 转换为量化模型（convert）
        torch.ao.quantization.convert(model, inplace=True)

        # 查看量化后模型
        print(f"\n量化后模型结构（部分）:")
        print(f"  fc1 权重 dtype: {model.fc1.weight.dtype}")
        print(f"  fc1 权重元素数: {model.fc1.weight.numel()}")

        # 对比模型大小
        # 注意：量化后部分权重仍以 int8 存储
        with torch.no_grad():
            quant_out = model(test_input)

        print(f"\nfloat32 模型大小: {get_model_size_mb(float_model):.6f} MB")
        print(f"量化后参数内存（粗估）: {count_params(float_model) * 1 / (1024*1024):.6f} MB (int8)")

        # 输出对比
        out_diff = (float_out - quant_out).abs()
        print(f"\n输出对比:")
        print(f"  float32 输出[0]: {float_out[0]}")
        print(f"  int8   输出[0]: {quant_out[0]}")
        print(f"  最大输出差异: {out_diff.max().item():.6f}")
        print(f"  平均输出差异: {out_diff.mean().item():.6f}")
        print("✅ PTQ 量化完成（输出存在轻微差异属于正常量化误差）")
    except Exception as e:
        print(f"⚠️ torch.ao.quantization 量化后端不可用: {e}")
        print("（fbgemm 后端在某些环境未编译，可改用 'x86' 或 'qnnpack' 后端）")
    print()


# ============================================================
# 四、量化感知训练（QAT）概念演示
# ============================================================

def demo_qat():
    """量化感知训练：训练时插入伪量化节点，让模型适应量化误差。"""
    print("=" * 60)
    print("三、量化感知训练（QAT）概念演示")
    print("=" * 60)

    torch.manual_seed(0)
    model = TinyMLP()
    model.train()

    try:
        # 设置 QAT 量化配置
        model.qconfig = torch.ao.quantization.get_default_qat_qconfig("fbgemm")
        print(f"QAT 量化配置: {model.qconfig}")

        # 插入伪量化节点（prepare_qat）
        torch.ao.quantization.prepare_qat(model, inplace=True)
        model.train()

        # 简短训练：模拟让模型适应量化噪声
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        criterion = nn.MSELoss()
        for step in range(20):
            x = torch.randn(16, 10)
            y = torch.randn(16, 2)
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            if step % 10 == 0:
                print(f"  QAT step {step}, loss={loss.item():.4f}")

        # 训练后转换为真正的量化模型
        model.eval()
        torch.ao.quantization.convert(model, inplace=True)
        print(f"\nQAT 训练后 fc1 权重 dtype: {model.fc1.weight.dtype}")
        print("✅ QAT 完成：模型在训练阶段已学会适应量化误差，通常精度优于纯 PTQ")
    except Exception as e:
        print(f"⚠️ QAT 量化后端不可用: {e}")
        print("（QAT 同样依赖量化后端；可参考 PTQ 部分手动量化理解原理）")
    print()


# ============================================================
# 五、模型大小与精度对比汇总
# ============================================================

def demo_comparison():
    """对比 float32 模型与模拟 int8 量化的参数体积。"""
    print("=" * 60)
    print("四、模型大小与精度对比汇总")
    print("=" * 60)

    torch.manual_seed(0)
    model = TinyMLP(in_dim=10, hid_dim=32, out_dim=2)
    model.eval()

    n_params = count_params(model)
    float_size = n_params * 4  # float32 每参数 4 字节
    int8_size = n_params * 1   # int8 每参数 1 字节

    print(f"模型参数量: {n_params}")
    print(f"float32 模型参数内存: {float_size} 字节 ({float_size/1024:.2f} KB)")
    print(f"int8   模型参数内存: {int8_size} 字节 ({int8_size/1024:.2f} KB)")
    print(f"理论压缩比: {float_size / int8_size:.1f}x")

    # 手动量化第一层权重，看精度
    w = model.fc1.weight.data
    q, scale = symmetric_quantize_int8(w)
    w_hat = dequantize(q, scale)
    err = (w - w_hat).abs()
    print(f"\n第一层权重量化精度:")
    print(f"  原始范围: [{w.min().item():.4f}, {w.max().item():.4f}]")
    print(f"  量化误差: 最大 {err.max().item():.6f}, 平均 {err.mean().item():.6f}")
    print(f"  相对误差: {(err.mean() / w.abs().mean()).item() * 100:.2f}%")
    print()


# ============================================================
# 主程序
# ============================================================

if __name__ == "__main__":
    print("模型量化演示\n")

    # 1. 手动量化原理（始终可运行）
    demo_manual_quantization()

    # 2. 训练后量化 PTQ
    demo_ptq()

    # 3. 量化感知训练 QAT
    demo_qat()

    # 4. 对比汇总
    demo_comparison()

    print("=" * 60)
    print("总结:")
    print("  - 量化将 float32 权重/激活压缩为 int8，理论 4x 压缩")
    print("  - PTQ：训练后直接量化，简单快速，可能有精度损失")
    print("  - QAT：训练时模拟量化，精度更高但需重新训练")
    print("  - 实际推理中 int8 运算可利用 SIMD 指令加速 2~3x")
    print("=" * 60)
