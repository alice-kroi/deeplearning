"""
02-经典CNN架构.py
==================
本脚本演示：
1. LeNet-5 简化版搭建
2. VGG-style block 堆叠
3. ResNet BasicBlock 从零实现
4. 在合成数据上训练 ResNet vs 无残差网络对比
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim


# ============================================================
# 一、LeNet 简化版
# ============================================================
class LeNet(nn.Module):
    """简化版 LeNet：Conv-Pool-Conv-Pool-FC-FC"""

    def __init__(self, num_classes=2):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 6, kernel_size=3, padding=1),  # 16×16 -> 16×16
            nn.ReLU(),
            nn.MaxPool2d(2),                            # 16×16 -> 8×8
            nn.Conv2d(6, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),                            # 8×8 -> 4×4
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(16 * 4 * 4, 120),
            nn.ReLU(),
            nn.Linear(120, 84),
            nn.ReLU(),
            nn.Linear(84, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def lenet_demo():
    print("=" * 60)
    print("一、LeNet 简化版")
    print("=" * 60)
    model = LeNet(num_classes=2)
    x = torch.randn(4, 1, 16, 16)
    out = model(x)
    print(f"输入: {tuple(x.shape)}")
    print(f"输出: {tuple(out.shape)}")
    # 打印每层输出尺寸
    print("各子模块输出:")
    for name, m in model.features.named_children():
        x = m(x)
        print(f"  {name}: {type(m).__name__} -> {tuple(x.shape)}")
    print(f"参数量: {sum(p.numel() for p in model.parameters())}")


# ============================================================
# 二、VGG-style block
# ============================================================
def vgg_block(in_ch, out_ch, n_conv):
    """返回 n 个 3×3 卷积 + 1 个 maxpool 的子模块"""
    layers = []
    for i in range(n_conv):
        layers.append(nn.Conv2d(in_ch if i == 0 else out_ch, out_ch,
                                kernel_size=3, padding=1))
        layers.append(nn.ReLU(inplace=True))
    layers.append(nn.MaxPool2d(2))
    return nn.Sequential(*layers)


class MiniVGG(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()
        self.features = nn.Sequential(
            vgg_block(1, 16, 2),    # 16×16 -> 8×8
            vgg_block(16, 32, 2),   # 8×8 -> 4×4
            vgg_block(32, 64, 2),   # 4×4 -> 2×2
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 2 * 2, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def vgg_demo():
    print("\n" + "=" * 60)
    print("二、MiniVGG（VGG-style block 堆叠）")
    print("=" * 60)
    model = MiniVGG(2)
    x = torch.randn(4, 1, 16, 16)
    out = model(x)
    print(f"输入: {tuple(x.shape)}, 输出: {tuple(out.shape)}")
    print(f"参数量: {sum(p.numel() for p in model.parameters())}")


# ============================================================
# 三、ResNet BasicBlock
# ============================================================
class BasicBlock(nn.Module):
    """ResNet 基础残差块"""
    expansion = 1

    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)

        # shortcut：若维度变化需 1×1 卷积对齐
        self.shortcut = nn.Identity()
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = out + self.shortcut(x)   # 残差相加
        return self.relu(out)


class MiniResNet(nn.Module):
    """简化版 ResNet：用 BasicBlock 堆叠"""

    def __init__(self, num_classes=2):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
        )
        # 三个 stage，每个 2 个 BasicBlock，逐步降采样与扩通道
        self.layer1 = self._make_layer(16, 16, num_blocks=2, stride=1)
        self.layer2 = self._make_layer(16, 32, num_blocks=2, stride=2)
        self.layer3 = self._make_layer(32, 64, num_blocks=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(64, num_classes)

    def _make_layer(self, in_ch, out_ch, num_blocks, stride):
        layers = [BasicBlock(in_ch, out_ch, stride=stride)]
        for _ in range(1, num_blocks):
            layers.append(BasicBlock(out_ch, out_ch, stride=1))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avgpool(x).flatten(1)
        return self.fc(x)


def resnet_demo():
    print("\n" + "=" * 60)
    print("三、MiniResNet（含 BasicBlock）")
    print("=" * 60)
    model = MiniResNet(2)
    x = torch.randn(4, 1, 16, 16)
    out = model(x)
    print(f"输入: {tuple(x.shape)}, 输出: {tuple(out.shape)}")
    print(f"参数量: {sum(p.numel() for p in model.parameters())}")


# ============================================================
# 四、对比：残差 vs 无残差（深层网络）
# ============================================================
class PlainBlock(nn.Module):
    """无残差的对应块，结构与 BasicBlock 一致但无 shortcut"""

    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out)   # 不加 shortcut


class PlainNet(nn.Module):
    """与 MiniResNet 同结构但无残差连接"""

    def __init__(self, num_classes=2, num_blocks_per_stage=4):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
        )
        # 故意加深 num_blocks_per_stage 以放大残差效果
        self.layer1 = self._make_layer(16, 16, num_blocks_per_stage, stride=1)
        self.layer2 = self._make_layer(16, 32, num_blocks_per_stage, stride=2)
        self.layer3 = self._make_layer(32, 64, num_blocks_per_stage, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(64, num_classes)

    def _make_layer(self, in_ch, out_ch, num_blocks, stride):
        layers = [PlainBlock(in_ch, out_ch, stride=stride)]
        for _ in range(1, num_blocks):
            layers.append(PlainBlock(out_ch, out_ch, stride=1))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x); x = self.layer2(x); x = self.layer3(x)
        x = self.avgpool(x).flatten(1)
        return self.fc(x)


class ResNetDeep(nn.Module):
    """与 PlainNet 同深度但使用 BasicBlock"""

    def __init__(self, num_classes=2, num_blocks_per_stage=4):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
        )
        self.layer1 = self._make_layer(16, 16, num_blocks_per_stage, stride=1)
        self.layer2 = self._make_layer(16, 32, num_blocks_per_stage, stride=2)
        self.layer3 = self._make_layer(32, 64, num_blocks_per_stage, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(64, num_classes)

    def _make_layer(self, in_ch, out_ch, num_blocks, stride):
        layers = [BasicBlock(in_ch, out_ch, stride=stride)]
        for _ in range(1, num_blocks):
            layers.append(BasicBlock(out_ch, out_ch, stride=1))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x); x = self.layer2(x); x = self.layer3(x)
        x = self.avgpool(x).flatten(1)
        return self.fc(x)


def make_image_data(n=200, size=16, n_classes=2):
    """合成"图像"分类数据：根据图像块统计特征分类"""
    torch.manual_seed(0)
    X = torch.randn(n, 1, size, size)
    # 标签：左上 4×4 块均值 > 0 为正类
    y = (X[:, :, :4, :4].mean(dim=(1, 2, 3)) > 0).long()
    return X, y


def compare_residual():
    print("\n" + "=" * 60)
    print("四、残差 vs 无残差：深层网络对比")
    print("=" * 60)
    X, y = make_image_data(200, 16, 2)
    n_train = 160
    Xtr, ytr = X[:n_train], y[:n_train]
    Xte, yte = X[n_train:], y[n_train:]

    depth = 4  # 每个 stage 的 block 数
    configs = {
        "PlainNet (无残差)": PlainNet(2, depth),
        "ResNet  (有残差)": ResNetDeep(2, depth),
    }
    for name, model in configs.items():
        torch.manual_seed(0)
        opt = optim.SGD(model.parameters(), lr=0.05, momentum=0.9, weight_decay=1e-4)
        losses = []
        for epoch in range(30):
            model.train()
            opt.zero_grad()
            out = model(Xtr)
            loss = F.cross_entropy(out, ytr)
            loss.backward()
            opt.step()
            losses.append(loss.item())
        model.eval()
        with torch.no_grad():
            test_acc = (model(Xte).argmax(1) == yte).float().mean().item()
        print(f"\n[{name}] 深度={depth*3} blocks")
        print(f"  初始 loss={losses[0]:.4f}, 最终 loss={losses[-1]:.4f}")
        print(f"  测试精度: {test_acc:.3f}")


if __name__ == "__main__":
    lenet_demo()
    vgg_demo()
    resnet_demo()
    compare_residual()
    print("\n全部演示完成。")
