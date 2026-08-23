import torch
import torch.nn as nn
import os


class SimpleModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(10, 32), nn.ReLU(), nn.Linear(32, 3))

    def forward(self, x):
        return self.net(x)


def export_onnx(model, path):
    model.eval()
    os.makedirs(os.path.dirname(path), exist_ok=True) if os.path.dirname(path) else None
    dummy = torch.randn(1, 10)
    torch.onnx.export(model, dummy, path, input_names=["input"], output_names=["output"], opset_version=14)
    return os.path.getsize(path)


def export_torchscript(model, path):
    model.eval()
    scripted = torch.jit.script(model)
    os.makedirs(os.path.dirname(path), exist_ok=True) if os.path.dirname(path) else None
    torch.jit.save(scripted, path)
    return os.path.getsize(path)


def run_model_export():
    print("=" * 60)
    print("模型导出演示")
    print("=" * 60)

    torch.manual_seed(42)
    model = SimpleModel()

    base_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "artifacts")
    onnx_path = os.path.join(base_dir, "model.onnx")
    ts_path = os.path.join(base_dir, "model.pt")

    onnx_size = export_onnx(model, onnx_path)
    ts_size = export_torchscript(model, ts_path)

    print(f"ONNX 模型: {onnx_size / 1024:.1f} KB")
    print(f"TorchScript 模型: {ts_size / 1024:.1f} KB")

    print("\n导出要点：")
    print("  1. ONNX: 跨框架部署，适合服务端")
    print("  2. TorchScript: PyTorch 生态，适合移动端")


if __name__ == "__main__":
    run_model_export()