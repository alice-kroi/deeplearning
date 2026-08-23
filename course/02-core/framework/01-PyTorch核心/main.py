import torch
from tensor_ops import demo_tensor_creation, demo_tensor_ops, demo_tensor_device, demo_inplace_ops
from autograd_demo import demo_autograd_basics, demo_requires_grad_control, demo_compute_graph, demo_gradient_accumulation
from custom_layer import demo_custom_layer
from parameter_mgmt import demo_parameter_management, demo_hooks, demo_state_dict_save_load, demo_train_eval_mode


def main():
    print("=" * 60)
    print("PyTorch 核心概念演示")
    print("=" * 60)

    print("\n" + "#" * 60)
    print("# 第一部分：Tensor 基础操作")
    print("#" * 60)
    demo_tensor_creation()
    demo_tensor_ops()
    demo_tensor_device()
    demo_inplace_ops()

    print("\n" + "#" * 60)
    print("# 第二部分：Autograd 自动求导")
    print("#" * 60)
    demo_autograd_basics()
    demo_requires_grad_control()
    demo_compute_graph()
    demo_gradient_accumulation()

    print("\n" + "#" * 60)
    print("# 第三部分：自定义 nn.Module 层")
    print("#" * 60)
    demo_custom_layer()

    print("\n" + "#" * 60)
    print("# 第四部分：参数管理与 Hook")
    print("#" * 60)
    demo_parameter_management()
    demo_hooks()
    demo_state_dict_save_load()
    demo_train_eval_mode()

    print("\n" + "=" * 60)
    print("所有演示完成！")
    print("=" * 60)


if __name__ == "__main__":
    main()