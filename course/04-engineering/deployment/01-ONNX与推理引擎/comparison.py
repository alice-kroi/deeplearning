import torch
import torch.nn as nn
import time
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from onnx_export import SimpleMLP, export_to_onnx


def benchmark_pytorch(model: nn.Module, input_tensor: torch.Tensor, num_runs: int = 100):
    model.eval()
    times = []
    with torch.no_grad():
        for _ in range(10):
            _ = model(input_tensor)
        for _ in range(num_runs):
            start = time.perf_counter()
            _ = model(input_tensor)
            times.append(time.perf_counter() - start)
    avg_time = sum(times) / len(times) * 1000
    return avg_time


def compare_outputs(model: nn.Module, model_path: str):
    print("PyTorch vs ONNX 输出对比")
    print("=" * 60)

    torch.manual_seed(42)
    x = torch.randn(8, 10)

    with torch.no_grad():
        pytorch_out = model(x)

    try:
        import onnxruntime as ort
        session = ort.InferenceSession(model_path)
        onnx_out = session.run(None, {"input": x.numpy()})[0]
        max_diff = abs(pytorch_out.numpy() - onnx_out).max()
        mean_diff = abs(pytorch_out.numpy() - onnx_out).mean()
        print(f"最大差异: {max_diff:.8f}")
        print(f"平均差异: {mean_diff:.8f}")
        if max_diff < 1e-5:
            print("✓ 精度一致（差异 < 1e-5）")
        elif max_diff < 1e-3:
            print("○ 精度可接受（差异 < 1e-3）")
        else:
            print("✗ 差异较大，需要检查")
    except ImportError:
        print("onnxruntime 未安装，跳过对比")


def run_comparison():
    print("=" * 60)
    print("PyTorch vs ONNX 综合对比")
    print("=" * 60)

    torch.manual_seed(42)
    model = SimpleMLP()
    model.eval()

    output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
    onnx_path = os.path.join(output_dir, "simple_mlp.onnx")

    onnx_available = True
    if not os.path.exists(onnx_path):
        result = export_to_onnx(model, onnx_path)
        if result is None:
            onnx_available = False
            print("ONNX 导出不可用，使用 TorchScript 对比")

    x = torch.randn(1, 10)

    print("\n1. PyTorch 基准测试:")
    pt_time = benchmark_pytorch(model, x, num_runs=200)
    print(f"   PyTorch 平均推理耗时: {pt_time:.3f} ms")

    if onnx_available:
        try:
            import onnxruntime as ort
            session = ort.InferenceSession(onnx_path)
            input_name = session.get_inputs()[0].name

            times = []
            for _ in range(20):
                session.run(None, {input_name: x.numpy()})
            for _ in range(200):
                start = time.perf_counter()
                session.run(None, {input_name: x.numpy()})
                times.append(time.perf_counter() - start)
            onnx_time = sum(times) / len(times) * 1000
            print(f"   ONNX 平均推理耗时: {onnx_time:.3f} ms")
            speedup = pt_time / onnx_time if onnx_time > 0 else 0
            print(f"   速度比: PyTorch/ONNX = {speedup:.2f}x")
        except ImportError:
            print("   onnxruntime 未安装，跳过 ONNX 基准测试")

        print("\n2. 模型大小对比:")
        pt_size = sum(p.numel() * p.element_size() for p in model.parameters())
        onnx_size = os.path.getsize(onnx_path)
        print(f"   PyTorch 模型大小: {pt_size / 1024:.1f} KB")
        print(f"   ONNX 模型大小: {onnx_size / 1024:.1f} KB")

        print("\n3. 输出精度对比:")
        compare_outputs(model, onnx_path)
    else:
        print("\n2. TorchScript 对比:")
        traced = torch.jit.trace(model, x)
        ts_time = benchmark_pytorch(traced, x, num_runs=200)
        print(f"   TorchScript 平均推理耗时: {ts_time:.3f} ms")
        print(f"   速度比: PyTorch/TorchScript = {pt_time/ts_time:.2f}x")

        pt_size = sum(p.numel() * p.element_size() for p in model.parameters())
        print(f"\n3. PyTorch 模型大小: {pt_size / 1024:.1f} KB")

    print("\n4. 功能对比:")
    print("   PyTorch: 动态图、灵活调试、训练友好")
    print("   ONNX:    静态图、跨平台部署、硬件加速")
    print("   关系:    PyTorch → ONNX 是导出过程，不是替代关系")


if __name__ == "__main__":
    run_comparison()