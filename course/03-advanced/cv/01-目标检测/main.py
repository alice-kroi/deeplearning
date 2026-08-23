import torch
import torch.nn as nn
import torch.optim as optim
import sys
import os
try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    HAS_MPL = False

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from detection_head import DetectionHead, bbox_iou, nms
from anchor_generator import generate_anchors
from target_assignment import match_anchors_to_gt
from synthetic_dataset import SyntheticDetectionDataset


def train_detection():
    print("=== 目标检测训练演示 ===")
    img_size = 64
    in_channels = 32
    num_anchors = 3
    num_classes = 2

    head = DetectionHead(in_channels, num_anchors, num_classes)
    total_params = sum(p.numel() for p in head.parameters())
    print(f"检测头参数量: {total_params:,}")

    dataset = SyntheticDetectionDataset(200, img_size=img_size)
    print(f"数据集大小: {len(dataset)}")

    optimizer = optim.Adam(head.parameters(), lr=0.001)
    cls_criterion = nn.CrossEntropyLoss(ignore_index=-1)
    reg_criterion = nn.SmoothL1Loss()

    anchors = generate_anchors(4, [16], ratios=[0.5, 1.0, 2.0], scales=[1.0])
    print(f"Anchor 数量: {len(anchors)}")

    losses = []
    for epoch in range(30):
        total_loss = 0.0
        for img, labels, bboxes in dataset:
            img = img.unsqueeze(0)
            feature = torch.randn(1, in_channels, 4, 4)
            cls_logits, reg_logits = head(feature)

            gt_boxes = torch.tensor(bboxes, dtype=torch.float32)
            if len(gt_boxes) == 0:
                continue
            anchor_labels, anchor_targets = match_anchors_to_gt(anchors, gt_boxes)

            cls_target = anchor_labels.clone()
            cls_target[cls_target > 0] -= 1
            cls_loss = cls_criterion(cls_logits.squeeze(0).permute(1, 2, 0).reshape(-1, num_classes),
                                     cls_target.reshape(-1))

            pos_mask = anchor_labels > 0
            if pos_mask.any():
                reg_pred = reg_logits.squeeze(0).permute(1, 2, 0).reshape(-1, 4)[pos_mask]
                reg_tgt = anchor_targets[pos_mask]
                reg_loss = reg_criterion(reg_pred, reg_tgt)
            else:
                reg_loss = torch.tensor(0.0)

            loss = cls_loss + reg_loss * 0.1
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        losses.append(total_loss)
        if (epoch + 1) % 10 == 0:
            print(f"  Epoch {epoch + 1}, Loss: {total_loss:.4f}")

    if HAS_MPL:
        plt.figure(figsize=(8, 4))
        plt.plot(losses, 'b-')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('目标检测训练曲线')
        plt.grid(True)
        plt.savefig('detection_loss.png', dpi=100, bbox_inches='tight')
        print("\n  训练曲线已保存: detection_loss.png")
        plt.close()


def main():
    print("=" * 60)
    print("  目标检测 — 完整演示")
    print("=" * 60)

    print("\n【1】检测组件演示")
    print("=" * 60)
    from detection_head import DetectionHead
    head = DetectionHead(32, 3, 2)
    x = torch.randn(2, 32, 8, 8)
    cls, reg = head(x)
    print(f"  分类: {list(cls.shape)}, 回归: {list(reg.shape)}")

    print("\n【2】Anchor 生成")
    print("=" * 60)
    anchors = generate_anchors(4, [8], ratios=[0.5, 1.0, 2.0], scales=[1.0])
    print(f"  生成 {len(anchors)} 个 anchor")

    print("\n【3】IoU 与 NMS")
    print("=" * 60)
    boxes = torch.tensor([[0, 0, 10, 10], [2, 2, 12, 12], [20, 20, 30, 30]], dtype=torch.float32)
    scores = torch.tensor([0.9, 0.7, 0.8])
    from detection_head import bbox_iou, nms
    ious = bbox_iou(boxes, boxes)
    print(f"  IoU 矩阵:\n{ious}")
    keep = nms(boxes, scores, threshold=0.5)
    print(f"  NMS 保留: {keep.tolist()}")

    print("\n【4】检测训练")
    print("=" * 60)
    train_detection()

    print("\n" + "=" * 60)
    print("  所有演示完成！")
    print("=" * 60)


if __name__ == "__main__":
    main()