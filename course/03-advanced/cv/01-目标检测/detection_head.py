import torch
import torch.nn as nn
import torch.nn.functional as F


def bbox_iou(boxes1, boxes2):
    inter_x1 = torch.max(boxes1[:, None, 0], boxes2[None, :, 0])
    inter_y1 = torch.max(boxes1[:, None, 1], boxes2[None, :, 1])
    inter_x2 = torch.min(boxes1[:, None, 2], boxes2[None, :, 2])
    inter_y2 = torch.min(boxes1[:, None, 3], boxes2[None, :, 3])
    inter = (inter_x2 - inter_x1).clamp(0) * (inter_y2 - inter_y1).clamp(0)
    area1 = (boxes1[:, 2] - boxes1[:, 0]) * (boxes1[:, 3] - boxes1[:, 1])
    area2 = (boxes2[:, 2] - boxes2[:, 0]) * (boxes2[:, 3] - boxes2[:, 1])
    union = area1[:, None] + area2[None, :] - inter
    return inter / union.clamp(min=1e-6)


def nms(boxes, scores, threshold=0.5):
    order = scores.argsort(descending=True)
    keep = []
    while order.numel() > 0:
        i = order[0].item()
        keep.append(i)
        if order.numel() == 1:
            break
        ious = bbox_iou(boxes[i:i+1], boxes[order[1:]])[0]
        order = order[1:][ious <= threshold]
    return torch.tensor(keep)


class DetectionHead(nn.Module):
    def __init__(self, in_channels, num_anchors, num_classes):
        super().__init__()
        self.num_anchors = num_anchors
        self.num_classes = num_classes
        self.cls = nn.Conv2d(in_channels, num_anchors * num_classes, 3, padding=1)
        self.reg = nn.Conv2d(in_channels, num_anchors * 4, 3, padding=1)

    def forward(self, x):
        cls = self.cls(x)
        reg = self.reg(x)
        return cls, reg


if __name__ == "__main__":
    print("=== 检测头演示 ===")
    in_channels, num_anchors, num_classes = 32, 3, 2
    head = DetectionHead(in_channels, num_anchors, num_classes)
    x = torch.randn(2, in_channels, 8, 8)
    cls, reg = head(x)
    print(f"输入特征图: {list(x.shape)}")
    print(f"分类输出: {list(cls.shape)}")
    print(f"回归输出: {list(reg.shape)}")
    total_params = sum(p.numel() for p in head.parameters())
    print(f"参数量: {total_params:,}")

    print("\n=== IoU 与 NMS 演示 ===")
    boxes = torch.tensor([
        [0, 0, 10, 10],
        [2, 2, 12, 12],
        [20, 20, 30, 30],
        [22, 22, 32, 32],
    ], dtype=torch.float32)
    scores = torch.tensor([0.9, 0.7, 0.8, 0.6])
    ious = bbox_iou(boxes, boxes)
    print(f"IoU 矩阵:\n{ious}")
    keep = nms(boxes, scores, threshold=0.5)
    print(f"NMS 保留的框索引: {keep.tolist()}")