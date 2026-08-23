import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kv_cache import run_kv_cache_demo
from paged_attention import run_paged_attention
from continuous_batching import run_continuous_batching
from prefix_caching import run_prefix_caching
from kv_quantization import run_kv_quantization


def main():
    print("=" * 60)
    print("课程：推理优化 KV Cache —— 代码演示")
    print("=" * 60)
    run_kv_cache_demo()
    run_paged_attention()
    run_continuous_batching()
    run_prefix_caching()
    run_kv_quantization()
    print("\n" + "=" * 60)
    print("总结: KV Cache 优化技术加速 LLM 推理")


if __name__ == "__main__":
    main()