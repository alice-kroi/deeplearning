import torch
from ddp_demo import demo_ddp, demo_data_parallel
from mixed_precision import demo_mixed_precision_cpu, demo_grad_scaler, demo_amp_training
from gradient_accumulation import demo_gradient_accumulation, demo_gradient_accumulation_with_amp
from selective_checkpointing import demo_checkpoint_basic, demo_checkpoint_memory


def main():
    print("=" * 60)
    print("分布式训练与优化演示")
    print("=" * 60)

    print("\n" + "#" * 60)
    print("# 第一部分：DDP 与 DataParallel")
    print("#" * 60)
    demo_ddp()
    demo_data_parallel()

    print("\n" + "#" * 60)
    print("# 第二部分：混合精度训练 (AMP)")
    print("#" * 60)
    demo_mixed_precision_cpu()
    demo_grad_scaler()
    demo_amp_training()

    print("\n" + "#" * 60)
    print("# 第三部分：梯度累加")
    print("#" * 60)
    demo_gradient_accumulation()
    demo_gradient_accumulation_with_amp()

    print("\n" + "#" * 60)
    print("# 第四部分：选择性检查点")
    print("#" * 60)
    demo_checkpoint_basic()
    demo_checkpoint_memory()

    print("\n" + "=" * 60)
    print("所有演示完成！")
    print("=" * 60)


if __name__ == "__main__":
    main()