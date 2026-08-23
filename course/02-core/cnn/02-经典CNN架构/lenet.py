import torch
import torch.nn as nn


class LeNet(nn.Module):
    """
    LeNet-5 实现

    结构: Conv1 → Pool1 → Conv2 → Pool2 → FC1 → FC2 → Output
    用于手写数字识别
    """

    def __init__(self, in_channels=1, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 6, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.AvgPool2d(kernel_size=2, stride=2),
            nn.Conv2d(6, 16, kernel_size=5),
            nn.ReLU(),
            nn.AvgPool2d(kernel_size=2, stride=2),
        )
        self.classifier = nn.Sequential(
            nn.Linear(16 * 5 * 5, 120),
            nn.ReLU(),
            nn.Linear(120, 84),
            nn.ReLU(),
            nn.Linear(84, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x


class LeNetModern(nn.Module):
    """
    现代改进版 LeNet

    使用 ReLU 替代 Sigmoid，MaxPool 替代 AvgPool，增加 Dropout
    """

    def __init__(self, in_channels=1, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 6, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(6, 16, kernel_size=5),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.classifier = nn.Sequential(
            nn.Linear(16 * 5 * 5, 120),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(120, 84),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(84, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x


def demo_lenet():
    """演示 LeNet 的结构与前向传播"""
    print("=" * 60)
    print("LeNet 架构演示")
    print("=" * 60)

    model = LeNet(in_channels=1, num_classes=10)
    print(f"\nLeNet-5 结构:\n{model}")

    x = torch.randn(1, 1, 28, 28)
    out = model(x)
    print(f"\n输入: {x.shape}")
    print(f"输出: {out.shape}")

    total_params = sum(p.numel() for p in model.parameters())
    print(f"总参数量: {total_params:,}")

    # 逐层观察输出尺寸
    print("\n逐层输出尺寸:")
    with torch.no_grad():
        x = torch.randn(1, 1, 28, 28)
        for name, module in model.named_modules():
            if isinstance(module, (nn.Conv2d, nn.AvgPool2d)):
                x = module(x)
                print(f"  {name}: {x.shape}")
            elif isinstance(module, nn.Linear):
                if x.dim() > 2:
                    x = x.view(x.size(0), -1)
                x = module(x)
                print(f"  {name}: {x.shape}")


if __name__ == "__main__":
    demo_lenet()