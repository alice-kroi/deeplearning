import torch
import torch.nn as nn
import os


class SimpleModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(10, 32),
            nn.ReLU(),
            nn.Linear(32, 3),
        )

    def forward(self, x):
        return self.net(x)


def export_torchscript(model: nn.Module, output_path: str):
    model.eval()
    scripted = torch.jit.script(model)
    os.makedirs(os.path.dirname(output_path), exist_ok=True) if os.path.dirname(output_path) else None
    torch.jit.save(scripted, output_path)
    file_size = os.path.getsize(output_path)
    print(f"TorchScript 模型已导出: {output_path}")
    print(f"文件大小: {file_size / 1024:.1f} KB")
    return scripted


def export_torchscript_trace(model: nn.Module, output_path: str):
    model.eval()
    dummy_input = torch.randn(1, 10)
    traced = torch.jit.trace(model, dummy_input)
    os.makedirs(os.path.dirname(output_path), exist_ok=True) if os.path.dirname(output_path) else None
    traced.save(output_path)
    file_size = os.path.getsize(output_path)
    print(f"TorchScript (trace) 已导出: {output_path}")
    print(f"文件大小: {file_size / 1024:.1f} KB")


def verify_torchscript(model_path: str):
    loaded = torch.jit.load(model_path)
    x = torch.randn(4, 10)
    with torch.no_grad():
        out = loaded(x)
    print(f"TorchScript 加载成功，输出形状: {out.shape}")
    return loaded


def run_torchscript_demo():
    print("=" * 60)
    print("TorchScript 导出演示")
    print("=" * 60)

    torch.manual_seed(42)
    model = SimpleModel()
    model.eval()

    output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
    ts_path = os.path.join(output_dir, "model_scripted.pt")
    ts_trace_path = os.path.join(output_dir, "model_traced.pt")

    print("1. Script 模式导出:")
    export_torchscript(model, ts_path)

    print("\n2. Trace 模式导出:")
    export_torchscript_trace(model, ts_trace_path)

    print("\n3. 验证加载:")
    verify_torchscript(ts_path)

    print("\nTorchScript 要点：")
    print("  1. Script: 解析 Python 源码，支持控制流")
    print("  2. Trace: 追踪实际执行路径，速度更快")
    print("  3. 可在无 Python 环境下运行（C++ API）")
    print("  4. 适合移动端部署（iOS/Android）")


if __name__ == "__main__":
    run_torchscript_demo()