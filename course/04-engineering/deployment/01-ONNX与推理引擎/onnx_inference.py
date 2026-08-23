import os
import sys

try:
    import onnxruntime as ort
    ONNXRUNTIME_AVAILABLE = True
except ImportError:
    ONNXRUNTIME_AVAILABLE = False

print(f"onnxruntime 状态: {'可用' if ONNXRUNTIME_AVAILABLE else '未安装（使用 PyTorch 原生推理代替）'}")


def create_session(model_path: str, use_gpu: bool = False):
    if not ONNXRUNTIME_AVAILABLE:
        return None
    providers = ["CPUExecutionProvider"]
    if use_gpu:
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    session = ort.InferenceSession(model_path, providers=providers)
    return session


def run_inference(session, input_data):
    if not ONNXRUNTIME_AVAILABLE or session is None:
        return None
    input_name = session.get_inputs()[0].name
    outputs = session.run(None, {input_name: input_data})
    return outputs[0]


def benchmark_onnx(model_path: str, num_runs: int = 100):
    if not ONNXRUNTIME_AVAILABLE:
        print("onnxruntime 未安装，跳过基准测试")
        return

    session = create_session(model_path)
    if session is None:
        return

    input_shape = session.get_inputs()[0].shape
    import numpy as np
    dummy = np.random.randn(1, *input_shape[1:]).astype(np.float32)

    import time

    times = []
    for _ in range(num_runs):
        start = time.perf_counter()
        run_inference(session, dummy)
        times.append(time.perf_counter() - start)

    avg_time = sum(times) / len(times) * 1000
    print(f"ONNX Runtime 推理 ({num_runs} 次):")
    print(f"  平均耗时: {avg_time:.3f} ms")
    print(f"  最小耗时: {min(times) * 1000:.3f} ms")
    print(f"  最大耗时: {max(times) * 1000:.3f} ms")
    return avg_time


def run_onnx_inference_demo():
    print("=" * 60)
    print("ONNX Runtime 推理演示")
    print("=" * 60)

    model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "simple_mlp.onnx")

    if not os.path.exists(model_path):
        print("ONNX 模型文件不存在，请先运行 onnx_export.py")
        print("运行: python onnx_export.py")
        return

    if ONNXRUNTIME_AVAILABLE:
        print("使用 ONNX Runtime 进行推理...")
        session = create_session(model_path)
        import numpy as np
        dummy = np.random.randn(4, 10).astype(np.float32)
        result = run_inference(session, dummy)
        print(f"输入形状: {dummy.shape}")
        print(f"输出形状: {result.shape}")
        print(f"输出前 3 行:\n{result[:3]}")
    else:
        print("onnxruntime 未安装，演示 PyTorch 原生推理")
        import torch
        from onnx_export import SimpleMLP
        model = SimpleMLP()
        model.eval()
        dummy = torch.randn(4, 10)
        with torch.no_grad():
            out = model(dummy)
        print(f"PyTorch 输出形状: {out.shape}")
        print(f"输出前 3 行:\n{out[:3]}")

    print("\nONNX Runtime 核心概念：")
    print("  1. Session: 加载 ONNX 模型并准备推理")
    print("  2. Provider: 执行后端（CPU/CUDA/TensorRT）")
    print("  3. 动态形状支持: dynamic_axes 允许 batch 变化")
    print("  4. 优化: graph optimization、多线程配置")


if __name__ == "__main__":
    run_onnx_inference_demo()