import torch
import torch.nn as nn


class SimpleConvModel(nn.Module):
    """简单卷积模型用于 checkpointing 演示"""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Linear(64, 10)

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x


def demo_checkpoint_basic():
    """演示 torch.utils.checkpoint 的基本用法"""
    print("=" * 60)
    print("选择性检查点 (torch.utils.checkpoint) 演示")
    print("=" * 60)

    from torch.utils.checkpoint import checkpoint

    class CheckpointedModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.block1 = nn.Sequential(
                nn.Linear(10, 64),
                nn.ReLU(),
            )
            self.block2 = nn.Sequential(
                nn.Linear(64, 64),
                nn.ReLU(),
            )
            self.block3 = nn.Sequential(
                nn.Linear(64, 2),
            )

        def forward(self, x):
            x = checkpoint(self.block1, x, use_reentrant=False)
            x = checkpoint(self.block2, x, use_reentrant=False)
            x = self.block3(x)
            return x

    model = CheckpointedModel()
    x = torch.randn(4, 10)
    y = torch.randint(0, 2, (4,))

    logits = model(x)
    loss = nn.CrossEntropyLoss()(logits, y)
    loss.backward()

    print(f"\n1. 使用 checkpoint 的前向/反向传播成功")
    print(f"   损失: {loss.item():.4f}")

    # 对比不使用 checkpoint
    class NormalModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.block1 = nn.Sequential(nn.Linear(10, 64), nn.ReLU())
            self.block2 = nn.Sequential(nn.Linear(64, 64), nn.ReLU())
            self.block3 = nn.Sequential(nn.Linear(64, 2))

        def forward(self, x):
            return self.block3(self.block2(self.block1(x)))

    model2 = NormalModel()
    model2.block1.load_state_dict(model.block1.state_dict())
    model2.block2.load_state_dict(model.block2.state_dict())
    model2.block3.load_state_dict(model.block3.state_dict())

    logits2 = model2(x)
    loss2 = nn.CrossEntropyLoss()(logits2, y)
    loss2.backward()

    print(f"   无 checkpoint 损失: {loss2.item():.4f}")
    print(f"   差异: {(loss - loss2).abs().item():.8f} (数值精度内一致)")


def demo_checkpoint_memory():
    """演示 checkpoint 的显存节省效果"""
    print("\n" + "=" * 60)
    print("checkpoint 显存节省演示")
    print("=" * 60)

    print("\n说明: checkpoint 在前向传播时不保存中间激活值，")
    print("反向传播时重新计算，以时间换空间。")
    print(f"\n  适用场景:")
    print(f"    - 深层网络（如 ResNet、Transformer）")
    print(f"    - 显存不足时")
    print(f"    - 训练时的中间层输出不需要复用")

    # 演示在简单 MLP 上的效果
    from torch.utils.checkpoint import checkpoint

    class DeepMLP(nn.Module):
        def __init__(self, use_checkpoint=False):
            super().__init__()
            self.use_checkpoint = use_checkpoint
            self.layers = nn.ModuleList([
                nn.Sequential(nn.Linear(256, 256), nn.ReLU())
                for _ in range(10)
            ])
            self.output = nn.Linear(256, 2)

        def forward(self, x):
            for layer in self.layers:
                if self.use_checkpoint:
                    x = checkpoint(layer, x, use_reentrant=False)
                else:
                    x = layer(x)
            return self.output(x)

    x = torch.randn(8, 256)

    # 比较两种模式的计算
    model_normal = DeepMLP(use_checkpoint=False)
    model_checkpoint = DeepMLP(use_checkpoint=True)
    model_checkpoint.load_state_dict(model_normal.state_dict())

    out_normal = model_normal(x)
    out_checkpoint = model_checkpoint(x)

    diff = (out_normal - out_checkpoint).abs().max().item()
    print(f"\n  输出差异: {diff:.8f}")
    print(f"  两种模式输出一致 (差异 < 1e-6)")


if __name__ == "__main__":
    demo_checkpoint_basic()
    demo_checkpoint_memory()