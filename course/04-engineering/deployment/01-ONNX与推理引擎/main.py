import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from onnx_export import run_onnx_export_demo
from onnx_inference import run_onnx_inference_demo
from comparison import run_comparison


def main():
    print("=" * 60)
    print("课程：ONNX 与推理引擎 —— 代码演示")
    print("=" * 60)

    run_onnx_export_demo()
    print()
    run_onnx_inference_demo()
    print()
    run_comparison()

    print("\n" + "=" * 60)
    print("总结")
    print("=" * 60)
    print("""
本课程演示了 ONNX 部署流程：
1. 导出: PyTorch → ONNX (torch.onnx.export)
2. 验证: ONNX checker 验证模型合法性
3. 推理: ONNX Runtime 加载并执行推理
4. 对比: PyTorch vs ONNX 精度与性能

关键要点：
- ONNX 是跨框架的中间表示，实现一次训练多端部署
- 导出前需设 model.eval()，使用 dummy_input 追踪
- dynamic_axes 支持动态 batch 大小
- ONNX Runtime 提供 CPU/GPU 多后端加速
""")


if __name__ == "__main__":
    main()