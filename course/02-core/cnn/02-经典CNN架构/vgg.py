import torch
import torch.nn as nn


class VGGBlock(nn.Module):
    """VGG 基本构建块: n 个 3×3 卷积 + 1 个 MaxPool"""

    def __init__(self, in_channels, out_channels, n_conv):
        super().__init__()
        layers = []
        for i in range(n_conv):
            layers.append(nn.Conv2d(in_channels if i == 0 else out_channels,
                                    out_channels, kernel_size=3, padding=1))
            layers.append(nn.BatchNorm2d(out_channels))
            layers.append(nn.ReLU(inplace=True))
        layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class VGG(nn.Module):
    """
    VGG 网络实现

    配置参数:
        vgg11: [1, 1, 2, 2, 2]
        vgg13: [2, 2, 2, 2, 2]
        vgg16: [2, 2, 3, 3, 3]
        vgg19: [2, 2, 4, 4, 4]
    """

    def __init__(self, in_channels=3, num_classes=10, config="vgg11"):
        super().__init__()

        configs = {
            "vgg11": [1, 1, 2, 2, 2],
            "vgg13": [2, 2, 2, 2, 2],
            "vgg16": [2, 2, 3, 3, 3],
            "vgg19": [2, 2, 4, 4, 4],
        }

        if config not in configs:
            raise ValueError(f"不支持的 VGG 配置: {config}")

        n_convs = configs[config]
        channels = [64, 128, 256, 512, 512]

        blocks = []
        prev_channels = in_channels
        for n_conv, out_ch in zip(n_convs, channels):
            blocks.append(VGGBlock(prev_channels, out_ch, n_conv))
            prev_channels = out_ch

        self.features = nn.Sequential(*blocks)
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


def demo_vgg():
    """演示 VGG 的结构"""
    print("=" * 60)
    print("VGG 架构演示")
    print("=" * 60)

    for config in ["vgg11", "vgg16"]:
        model = VGG(in_channels=3, num_classes=10, config=config)
        x = torch.randn(1, 3, 32, 32)
        out = model(x)
        total_params = sum(p.numel() for p in model.parameters())
        print(f"\n{config.upper()}:")
        print(f"  输出: {out.shape}")
        print(f"  参数量: {total_params:,}")


if __name__ == "__main__":
    demo_vgg()