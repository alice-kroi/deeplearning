import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lora import run_lora_demo
from qlora import run_qlora_demo
from adapter import run_adapter_demo
from merge_weights import run_merge_weights_demo
from comparison import compare_peft_methods


def main():
    print("=" * 60)
    print("课程：高效微调 PEFT —— 代码演示")
    print("=" * 60)
    run_lora_demo()
    run_qlora_demo()
    run_adapter_demo()
    run_merge_weights_demo()
    compare_peft_methods()
    print("\n" + "=" * 60)
    print("总结: PEFT 方法高效微调大模型，节省显存和计算")


if __name__ == "__main__":
    main()