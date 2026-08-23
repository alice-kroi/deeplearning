import torch
import torch.nn as nn


class DetectionHead(nn.Module):
    """
    简化版检测头

    在特征图上做 1×1 卷积预测:
        - 分类分数 (num_classes + 1，含背景)
        - 边界框回归 (dx, dy, dw, dh)
    """

    def __init__(self, in_channels, num_anchors, num_classes):
        super().__init__()
        self.num_anchors = num_anchors
        self.num_classes = num_classes

        self.cls_head = nn.Conv2d(in_channels, num_anchors * (num_classes + 1), kernel_size=1)
        self.reg_head = nn.Conv2d(in_channels, num_anchors * 4, kernel_size=1)

    def forward(self, x):
        B, C, H, W = x.shape

        cls_logits = self.cls_head(x)
        cls_logits = cls_logits.view(B, self.num_anchors, self.num_classes + 1, H, W)
        cls_logits = cls_logits.permute(0, 3, 4, 1, 2).reshape(B, -1, self.num_classes + 1)

        reg_preds = self.reg_head(x)
        reg_preds = reg_preds.view(B, self.num_anchors, 4, H, W)
        reg_preds = reg_preds.permute(0, 3, 4, 1, 2).reshape(B, -1, 4)

        return cls_logits, reg_preds


class SimpleDetector(nn.Module):
    """
    简化版单阶段检测器

    结构: 简单卷积骨干 + 检测头
    """

    def __init__(self, in_channels=3, num_classes=3):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
        )

        self.num_anchors = 3
        self.head = DetectionHead(128, self.num_anchors, num_classes)

    def forward(self, x):
        features = self.backbone(x)
        cls_logits, reg_preds = self.head(features)
        return cls_logits, reg_preds


class DetectionLoss(nn.Module):
    """
    简化版检测损失

    包含: 分类损失 + 回归损失 (Smooth L1)
    """

    def __init__(self, num_classes=3):
        super().__init__()
        self.num_classes = num_classes
        self.cls_loss_fn = nn.CrossEntropyLoss(ignore_index=-1)
        self.reg_loss_fn = nn.SmoothL1Loss()

    def forward(self, cls_logits, reg_preds, targets):
        cls_targets = targets[:, :, 0].long()
        reg_targets = targets[:, :, 1:]

        cls_loss = self.cls_loss_fn(
            cls_logits.reshape(-1, self.num_classes + 1),
            cls_targets.reshape(-1),
        )

        pos_mask = cls_targets > 0
        if pos_mask.sum() > 0:
            reg_loss = self.reg_loss_fn(
                reg_preds[pos_mask],
                reg_targets[pos_mask],
            )
        else:
            reg_loss = torch.tensor(0.0, device=cls_logits.device)

        return cls_loss + reg_loss


def demo_detection_head():
    """演示检测头"""
    print("=" * 60)
    print("简化检测头演示")
    print("=" * 60)

    model = SimpleDetector(in_channels=3, num_classes=3)
    print(f"\n模型结构:\n{model}")

    x = torch.randn(2, 3, 64, 64)
    cls_logits, reg_preds = model(x)

    print(f"\n输入: {x.shape}")
    print(f"分类 logits: {cls_logits.shape}")
    print(f"回归预测: {reg_preds.shape}")

    total_params = sum(p.numel() for p in model.parameters())
    print(f"总参数量: {total_params:,}")


def demo_detection_loss():
    """演示检测损失"""
    print("\n" + "=" * 60)
    print("检测损失演示")
    print("=" * 60)

    num_classes = 3
    loss_fn = DetectionLoss(num_classes=num_classes)

    cls_logits = torch.randn(2, 3*8*8, num_classes + 1)
    reg_preds = torch.randn(2, 3*8*8, 4)

    targets = torch.zeros(2, 3*8*8, 5)
    targets[:, :, 0] = torch.randint(0, num_classes + 1, (2, 3*8*8)).float()
    targets[:, :, 1:] = torch.randn(2, 3*8*8, 4)

    loss = loss_fn(cls_logits, reg_preds, targets)
    print(f"\n检测损失: {loss.item():.4f}")


if __name__ == "__main__":
    demo_detection_head()
    demo_detection_loss()