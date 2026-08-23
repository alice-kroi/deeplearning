import torch
import torch.nn as nn


def demo_parameter_management():
    """演示 nn.Module 的参数管理"""
    print("=" * 60)
    print("nn.Module 参数管理")
    print("=" * 60)

    class MyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = nn.Linear(10, 32)
            self.bn1 = nn.BatchNorm1d(32)
            self.fc2 = nn.Linear(32, 2)
            self.register_buffer("counter", torch.tensor(0))

        def forward(self, x):
            self.counter += 1
            return self.fc2(self.bn1(torch.relu(self.fc1(x))))

    model = MyModel()

    # 查看所有参数
    print("\n1. 可学习参数 (parameters):")
    for name, param in model.named_parameters():
        print(f"   {name}: shape={param.shape}, requires_grad={param.requires_grad}")

    # 查看所有 buffer
    print("\n2. 非学习状态 (buffers):")
    for name, buf in model.named_buffers():
        print(f"   {name}: shape={buf.shape}")

    # state_dict
    print("\n3. state_dict 键:")
    for key in model.state_dict():
        print(f"   {key}")


def demo_hooks():
    """演示 nn.Module 的 hook 机制"""
    print("\n" + "=" * 60)
    print("nn.Module Hook 机制")
    print("=" * 60)

    class SimpleModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = nn.Linear(10, 32)
            self.fc2 = nn.Linear(32, 16)
            self.fc3 = nn.Linear(16, 2)

        def forward(self, x):
            x = torch.relu(self.fc1(x))
            x = torch.relu(self.fc2(x))
            x = self.fc3(x)
            return x

    model = SimpleModel()
    activations = {}

    def forward_hook(name):
        def hook_fn(module, input, output):
            activations[name] = {
                "mean": output.mean().item(),
                "std": output.std().item(),
                "shape": output.shape,
            }
        return hook_fn

    hooks = []
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            hook = module.register_forward_hook(forward_hook(name))
            hooks.append(hook)

    x = torch.randn(8, 10)
    out = model(x)

    print("\n各层激活统计:")
    for name, stats in activations.items():
        print(f"  {name}: shape={stats['shape']}, mean={stats['mean']:.4f}, std={stats['std']:.4f}")

    # 移除 hooks
    for hook in hooks:
        hook.remove()


def demo_state_dict_save_load():
    """演示 state_dict 的保存与加载"""
    print("\n" + "=" * 60)
    print("state_dict 保存与加载")
    print("=" * 60)

    model = nn.Sequential(
        nn.Linear(10, 32),
        nn.ReLU(),
        nn.Linear(32, 2),
    )

    # 保存 state_dict
    torch.save(model.state_dict(), "test_model.pt")
    print("\n1. 保存 state_dict 完成")

    # 加载到新模型
    new_model = nn.Sequential(
        nn.Linear(10, 32),
        nn.ReLU(),
        nn.Linear(32, 2),
    )
    new_model.load_state_dict(torch.load("test_model.pt"))
    print("2. 加载 state_dict 完成")

    # 验证参数一致
    for (n1, p1), (n2, p2) in zip(model.named_parameters(), new_model.named_parameters()):
        assert (p1 == p2).all(), f"参数不一致: {n1} vs {n2}"
    print("3. 参数一致性验证通过")

    import os
    os.remove("test_model.pt")
    print("4. 清理临时文件")


def demo_train_eval_mode():
    """演示 train/eval 模式切换"""
    print("\n" + "=" * 60)
    print("train / eval 模式切换")
    print("=" * 60)

    model = nn.Sequential(
        nn.Linear(10, 32),
        nn.BatchNorm1d(32),
        nn.ReLU(),
        nn.Dropout(0.5),
        nn.Linear(32, 2),
    )

    print(f"\n默认模式: {'训练' if model.training else '推理'}")

    model.train()
    print(f"model.train() 后: {'训练' if model.training else '推理'}")

    model.eval()
    print(f"model.eval() 后: {'训练' if model.training else '推理'}")

    # 各子模块模式
    for name, module in model.named_modules():
        if isinstance(module, (nn.BatchNorm1d, nn.Dropout)):
            print(f"  {name}: training={module.training}")


if __name__ == "__main__":
    demo_parameter_management()
    demo_hooks()
    demo_state_dict_save_load()
    demo_train_eval_mode()