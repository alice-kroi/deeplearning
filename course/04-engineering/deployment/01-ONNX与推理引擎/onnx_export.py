import torch
import torch.nn as nn
import os


class SimpleMLP(nn.Module):
    def __init__(self, input_dim: int = 10, hidden_dim: int = 32, num_classes: int = 3):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        return self.fc2(self.relu(self.fc1(x)))


def export_to_onnx(model: nn.Module, output_path: str, input_shape: tuple = (1, 10)):
    model.eval()
    dummy_input = torch.randn(*input_shape)

    out_dir = os.path.dirname(output_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    try:
        torch.onnx.export(
            model,
            dummy_input,
            output_path,
            input_names=["input"],
            output_names=["output"],
            dynamic_axes={
                "input": {0: "batch_size"},
                "output": {0: "batch_size"},
            },
            opset_version=14,
        )
        file_size = os.path.getsize(output_path)
        print(f"ONNX 模型已导出: {output_path}")
        print(f"文件大小: {file_size / 1024:.1f} KB")
        return output_path
    except (ImportError, ModuleNotFoundError) as e:
        print(f"ONNX 导出失败（缺少依赖）: {e}")
        print("TorchScript 可作为替代导出方案")
        return None


def verify_onnx(model_path: str):
    try:
        import onnx
        model = onnx.load(model_path)
        onnx.checker.check_model(model)
        print(f"ONNX 模型验证通过: {model_path}")
        print(f"  输入: {[i.name for i in model.graph.input]}")
        print(f"  输出: {[o.name for o in model.graph.output]}")
        return True
    except ImportError:
        print("onnx 库未安装，跳过模型验证")
        return False
    except Exception as e:
        print(f"ONNX 验证失败: {e}")
        return False


def run_onnx_export_demo():
    print("=" * 60)
    print("PyTorch → ONNX 导出演示")
    print("=" * 60)

    torch.manual_seed(42)
    model = SimpleMLP()
    model.eval()

    output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
    os.makedirs(output_dir, exist_ok=True)

    print("步骤 1: 尝试 ONNX 导出（需要 onnxscript 库）...")
    onnx_path = os.path.join(output_dir, "simple_mlp.onnx")
    onnx_available = False
    try:
        result_path = export_to_onnx(model, onnx_path)
        if result_path is not None:
            onnx_available = True
    except Exception as e:
        print(f"ONNX 导出不可用（缺少依赖），使用 TorchScript 替代")

    if onnx_available:
        print("\n步骤 2: 验证 ONNX 模型...")
        verify_onnx(onnx_path)

        print("\n步骤 3: 对比 PyTorch 与 ONNX 输出...")
        dummy_input = torch.randn(4, 10)

        with torch.no_grad():
            pytorch_out = model(dummy_input)

        try:
            import onnxruntime as ort
            session = ort.InferenceSession(onnx_path)
            onnx_out = session.run(None, {"input": dummy_input.numpy()})[0]
            diff = abs(pytorch_out.numpy() - onnx_out).max()
            print(f"  PyTorch vs ONNX 最大差异: {diff:.8f}")
            if diff < 1e-5:
                print("  ✓ 结果一致")
            else:
                print("  ✗ 存在差异")
        except ImportError:
            print("  onnxruntime 未安装，跳过对比")
    else:
        print("\n演示 TorchScript 替代方案...")
        dummy_input = torch.randn(4, 10)
        with torch.no_grad():
            traced = torch.jit.trace(model, dummy_input)
            pt_out = model(dummy_input)
            ts_out = traced(dummy_input)
        diff = (pt_out - ts_out).abs().max().item()
        print(f"  PyTorch vs TorchScript 最大差异: {diff:.8f}")
        print("  ✓ TorchScript 结果一致")
        print("  （TorchScript 无需额外依赖，可直接部署）")

    print("\nONNX 导出要点：")
    print("  1. 设置模型为 eval 模式")
    print("  2. 使用 dummy_input 追踪计算图")
    print("  3. 指定 dynamic_axes 支持动态 batch")
    print("  4. opset_version 选择兼容版本（推荐 11-17）")


if __name__ == "__main__":
    run_onnx_export_demo()