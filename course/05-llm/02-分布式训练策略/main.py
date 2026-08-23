import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from memory_analysis import run_memory_analysis
from ring_allreduce import run_ring_allreduce_demo
from tensor_parallel import run_tensor_parallel_demo
from ddp_demo import run_ddp_demo
from gradient_accumulation import run_gradient_accumulation_demo


def main():
    print("=" * 60)
    print("课程：分布式训练策略 —— 代码演示")
    print("=" * 60)
    run_memory_analysis()
    print()
    run_ring_allreduce_demo()
    print()
    run_tensor_parallel_demo()
    print()
    run_ddp_demo()
    print()
    run_gradient_accumulation_demo()
    print("\n" + "=" * 60)
    print("总结")
    print("=" * 60)
    print("""
分布式训练策略：
1. 数据并行: DDP 多 GPU 数据分片 + 梯度同步
2. 张量并行: 单层切分到多 GPU
3. 流水线并行: 按层切分，减少气泡
4. 3D 并行: 数据+张量+流水线组合
5. 梯度累积: 小 batch 模拟大 batch
""")


if __name__ == "__main__":
    main()