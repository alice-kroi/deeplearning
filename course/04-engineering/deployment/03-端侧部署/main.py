import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from torchscript import run_torchscript_demo
from mobile_concepts import run_mobile_concepts_demo
from size_comparison import run_size_comparison


def main():
    print("=" * 60)
    print("课程：端侧部署 —— 代码演示")
    print("=" * 60)

    run_torchscript_demo()
    print()
    run_mobile_concepts_demo()
    print()
    run_size_comparison()

    print("\n" + "=" * 60)
    print("总结")
    print("=" * 60)
    print("""
端侧部署流程：
1. 模型导出: PyTorch → TorchScript / ONNX
2. 格式转换: TorchScript → CoreML / TFLite / NCNN
3. 量化压缩: FP32 → INT8 / FP16
4. 嵌入 App: C++/Java/ObjC 加载模型推理
5. 硬件加速: NPU/GPU/DSP 推理优化
""")


if __name__ == "__main__":
    main()