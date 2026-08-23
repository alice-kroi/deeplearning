import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rope import run_rope
from position_interpolation import run_position_interpolation
from flash_attention import run_flash_attention
from needle_in_haystack import run_needle_eval


def main():
    print("=" * 60)
    print("课程：长上下文技术 —— 代码演示")
    print("=" * 60)
    run_rope()
    run_position_interpolation()
    run_flash_attention()
    run_needle_eval()
    print("\n总结: 长上下文技术扩展 LLM 的有效上下文窗口")


if __name__ == "__main__":
    main()