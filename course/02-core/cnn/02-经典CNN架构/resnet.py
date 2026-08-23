import torch
import torch.nn as nn


class BasicBlock(nn.Module):
    """
    ResNet 基础残差块

    结构: Conv3×3 → BN → ReLU → Conv3×3 → BN + shortcut → ReLU
    """

    expansion = 1

    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)

        self.shortcut = nn.Identity()
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = out + self.shortcut(x)
        return self.relu(out)


class Bottleneck(nn.Module):
    """
    ResNet Bottleneck 残差块

    结构: Conv1×1(降维) → Conv3×3 → Conv1×1(升维) + shortcut
    """

    expansion = 4

    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.conv3 = nn.Conv2d(out_ch, out_ch * self.expansion, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_ch * self.expansion)
        self.relu = nn.ReLU(inplace=True)

        self.shortcut = nn.Identity()
        if stride != 1 or in_ch != out_ch * self.expansion:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch * self.expansion, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch * self.expansion),
            )

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        out = out + self.shortcut(x)
        return self.relu(out)


class ResNet(nn.Module):
    """
    ResNet 实现

    支持 ResNet-18, 34 (BasicBlock) 和 ResNet-50, 101, 152 (Bottleneck)
    """

    def __init__(self, in_channels=3, num_classes=10, resnet_type="resnet18"):
        super().__init__()

        configs = {
            "resnet18": (BasicBlock, [2, 2, 2, 2]),
            "resnet34": (BasicBlock, [3, 4, 6, 3]),
            "resnet50": (Bottleneck, [3, 4, 6, 3]),
            "resnet101": (Bottleneck, [3, 4, 23, 3]),
            "resnet152": (Bottleneck, [3, 8, 36, 3]),
        }

        if resnet_type not in configs:
            raise ValueError(f"不支持的 ResNet 类型: {resnet_type}")

        block, num_blocks = configs[resnet_type]
        self.in_ch = 64

        self.conv1 = nn.Conv2d(in_channels, 64, 7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(3, stride=2, padding=1)

        self.layer1 = self._make_layer(block, 64, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, 128, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(block, 256, num_blocks[2], stride=2)
        self.layer4 = self._make_layer(block, 512, num_blocks[3], stride=2)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512 * block.expansion, num_classes)

        # 权重初始化
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def _make_layer(self, block, out_ch, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for stride in strides:
            layers.append(block(self.in_ch, out_ch, stride))
            self.in_ch = out_ch * block.expansion
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x


def demo_resnet():
    """演示 ResNet 的结构"""
    print("=" * 60)
    print("ResNet 架构演示")
    print("=" * 60)

    for res_type in ["resnet18", "resnet50"]:
        model = ResNet(in_channels=3, num_classes=10, resnet_type=res_type)
        x = torch.randn(1, 3, 224, 224)
        out = model(x)
        total_params = sum(p.numel() for p in model.parameters())
        print(f"\n{res_type}:")
        print(f"  输出: {out.shape}")
        print(f"  参数量: {total_params:,}")

    # 展示 BasicBlock 结构
    print("\nBasicBlock 结构:")
    block = BasicBlock(64, 64)
    print(block)
    x = torch.randn(2, 64, 56, 56)
    out = block(x)
    print(f"  输入: {x.shape}, 输出: {out.shape}")


if __name__ == "__main__":
    demo_resnet()