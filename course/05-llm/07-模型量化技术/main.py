import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from basic_quant import run_basic_quant
from group_quant import run_group_quant
from gptq import run_gptq
from smoothquant import run_smoothquant
from nf4 import run_nf4


def main():
    print("=" * 60)
    print("课程：模型量化技术 —— 代码演示")
    print("=" * 60)
    run_basic_quant()
    run_group_quant()
    run_gptq()
    run_smoothquant()
    run_nf4()
    print("\n" + "=" * 60)
    print("总结: 量化技术压缩模型，4-bit 量化实现 4x 压缩")


if __name__ == "__main__":
    main()