"""目标检测演示：IoU、NMS、Anchor、简化检测头训练。
运行：python 01-目标检测.py
依赖：torch（CPU 即可，秒级运行）
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------- 1. IoU 计算 ----------
def bbox_iou(boxes1, boxes2):
    """计算两组框的 IoU。
    boxes1: (N, 4)  boxes2: (M, 4)  -> (N, M)
    框格式: (x1, y1, x2, y2)
    """
    # 交集左上右下
    inter_x1 = torch.max(boxes1[:, None, 0], boxes2[None, :, 0])
    inter_y1 = torch.max(boxes1[:, None, 1], boxes2[None, :, 1])
    inter_x2 = torch.min(boxes1[:, None, 2], boxes2[None, :, 2])
    inter_y2 = torch.min(boxes1[:, None, 3], boxes2[None, :, 3])
    # 交集面积（clamp 防负数）
    inter = (inter_x2 - inter_x1).clamp(0) * (inter_y2 - inter_y1).clamp(0)
    # 各自面积
    area1 = (boxes1[:, 2] - boxes1[:, 0]) * (boxes1[:, 3] - boxes1[:, 1])
    area2 = (boxes2[:, 2] - boxes2[:, 0]) * (boxes2[:, 3] - boxes2[:, 1])
    union = area1[:, None] + area2[None, :] - inter
    return inter / union.clamp(min=1e-6)


# ---------- 2. NMS ----------
def nms(boxes, scores, threshold=0.5):
    """非极大值抑制。
    boxes: (N, 4)  scores: (N,)  -> keep: list[int]
    """
    order = scores.argsort(descending=True)
    keep = []
    while order.numel() > 0:
        i = order[0].item()
        keep.append(i)
        if order.numel() == 1:
            break
        # 计算 i 与剩余框的 IoU
        ious = bbox_iou(boxes[i : i + 1], boxes[order[1:]])[0]
        # 保留 IoU <= threshold 的
        order = order[1:][ious <= threshold]
    return torch.tensor(keep, dtype=torch.long)


# ---------- 3. 坐标转换 ----------
def xyxy_to_cxcywh(boxes):
    """(x1,y1,x2,y2) -> (cx,cy,w,h)"""
    cx = (boxes[:, 0] + boxes[:, 2]) / 2
    cy = (boxes[:, 1] + boxes[:, 3]) / 2
    w = boxes[:, 2] - boxes[:, 0]
    h = boxes[:, 3] - boxes[:, 1]
    return torch.stack([cx, cy, w, h], dim=-1)


def cxcywh_to_xyxy(boxes):
    cx, cy, w, h = boxes[..., 0], boxes[..., 1], boxes[..., 2], boxes[..., 3]
    x1 = cx - w / 2
    y1 = cy - h / 2
    x2 = cx + w / 2
    y2 = cy + h / 2
    return torch.stack([x1, y1, x2, y2], dim=-1)


# ---------- 4. 生成 Anchor ----------
def generate_anchors(feature_size, image_size, scales, ratios):
    """在特征图每个位置生成 anchor。"""
    fh, fw = feature_size
    stride_h = image_size[0] / fh
    stride_w = image_size[1] / fw
    anchors = []
    for i in range(fh):
        for j in range(fw):
            cx = (j + 0.5) * stride_w
            cy = (i + 0.5) * stride_h
            for s in scales:
                for r in ratios:
                    w = s * (r ** 0.5)
                    h = s / (r ** 0.5)
                    anchors.append([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])
    return torch.tensor(anchors, dtype=torch.float32)


# ---------- 5. 简化检测头 ----------
class DetectionHead(nn.Module):
    """简化的检测头：分类 + 回归两个分支。"""

    def __init__(self, in_channels, num_anchors, num_classes):
        super().__init__()
        self.num_anchors = num_anchors
        self.num_classes = num_classes
        # 共享特征
        self.shared = nn.Sequential(
            nn.Conv2d(in_channels, 64, 3, padding=1),
            nn.ReLU(),
        )
        # 分类分支
        self.cls = nn.Conv2d(64, num_anchors * num_classes, 3, padding=1)
        # 回归分支
        self.reg = nn.Conv2d(64, num_anchors * 4, 3, padding=1)

    def forward(self, x):
        h = self.shared(x)
        cls = self.cls(h)  # (B, A*C, H, W)
        reg = self.reg(h)  # (B, A*4, H, W)
        return cls, reg


# ---------- 6. 合成检测数据 ----------
def make_detection_sample(image_size=32, num_objects=2, num_classes=3):
    """生成一张合成图像与对应标注。"""
    img = torch.zeros(1, image_size, image_size)
    boxes = []
    labels = []
    for _ in range(num_objects):
        w = torch.randint(6, 12, (1,)).item()
        h = torch.randint(6, 12, (1,)).item()
        x1 = torch.randint(0, image_size - w, (1,)).item()
        y1 = torch.randint(0, image_size - h, (1,)).item()
        x2, y2 = x1 + w, y1 + h
        c = torch.randint(0, num_classes, (1,)).item()
        # 在图像上画方块（不同类别不同灰度）
        img[0, y1:y2, x1:x2] = 0.3 + 0.3 * c
        boxes.append([x1, y1, x2, y2])
        labels.append(c)
    return img, torch.tensor(boxes, dtype=torch.float32), torch.tensor(labels)


def main():
    torch.manual_seed(0)
    print("=" * 60)
    print("1. IoU 计算测试")
    box_a = torch.tensor([[0, 0, 10, 10]], dtype=torch.float32)
    box_b = torch.tensor([[5, 5, 15, 15]], dtype=torch.float32)
    iou = bbox_iou(box_a, box_b)
    print(f"  框A [0,0,10,10] 与 框B [5,5,15,15] 的 IoU = {iou[0,0].item():.4f}")
    print(f"  （预期: 交集 5x5=25, 并集 100+100-25=175, IoU=25/175≈0.143）")

    box_c = torch.tensor([[0, 0, 10, 10]], dtype=torch.float32)
    box_d = torch.tensor([[2, 2, 8, 8]], dtype=torch.float32)
    iou2 = bbox_iou(box_c, box_d)
    print(f"  框C [0,0,10,10] 与 框D [2,2,8,8] 的 IoU = {iou2[0,0].item():.4f}")

    print("=" * 60)
    print("2. NMS 演示")
    boxes = torch.tensor(
        [
            [10, 10, 20, 20],  # 物体 A
            [11, 11, 21, 21],  # 与 A 高度重叠
            [12, 12, 22, 22],  # 与 A 高度重叠
            [40, 40, 50, 50],  # 物体 B
            [41, 41, 51, 51],  # 与 B 重叠
        ],
        dtype=torch.float32,
    )
    scores = torch.tensor([0.9, 0.8, 0.7, 0.85, 0.6])
    keep = nms(boxes, scores, threshold=0.3)
    print(f"  原始框数: {len(boxes)}")
    print(f"  NMS 后保留索引: {keep.tolist()}")
    print(f"  保留框: {boxes[keep].tolist()}")

    print("=" * 60)
    print("3. Anchor 生成")
    anchors = generate_anchors(
        feature_size=(4, 4), image_size=(32, 32),
        scales=[8, 12], ratios=[1.0, 2.0],
    )
    print(f"  特征图 4x4, 2 尺度 x 2 比例 = 4 anchors/位置")
    print(f"  总 anchor 数: {len(anchors)} (应 = 4*4*4 = 64)")
    print(f"  前 3 个 anchor: {anchors[:3].tolist()}")

    print("=" * 60)
    print("4. 检测头前向测试")
    head = DetectionHead(in_channels=32, num_anchors=4, num_classes=3)
    feat = torch.randn(1, 32, 4, 4)  # 假设 backbone 输出
    cls, reg = head(feat)
    print(f"  特征图输入: {tuple(feat.shape)}")
    print(f"  分类输出: {tuple(cls.shape)}  (应 = (1, 4*3, 4, 4))")
    print(f"  回归输出: {tuple(reg.shape)}  (应 = (1, 4*4, 4, 4))")

    print("=" * 60)
    print("5. 合成检测数据演示")
    img, gt_boxes, gt_labels = make_detection_sample(32, num_objects=2)
    print(f"  图像 shape: {tuple(img.shape)}")
    print(f"  真实框: {gt_boxes.tolist()}")
    print(f"  标签: {gt_labels.tolist()}")

    # 简化训练：让检测头学会预测物体存在性（仅分类分支）
    print("\n  简化训练：分类分支（每个位置是否有物体）")
    # 把图像当作特征图（简化）
    head = DetectionHead(in_channels=1, num_anchors=1, num_classes=4)  # 3类+背景
    opt = torch.optim.Adam(head.parameters(), lr=1e-3)

    for step in range(100):
        img, gt_boxes, gt_labels = make_detection_sample(32, num_objects=2)
        x = img.unsqueeze(0)  # (1, 1, 32, 32)
        cls, reg = head(x)
        # 简化：把 cls 当作全图分类（取中心点）
        cls_center = cls[0, :, 16, 16]  # (4,)
        # 构造简化目标：第一个物体的类别
        target = torch.zeros(4)
        if len(gt_labels) > 0:
            target[gt_labels[0]] = 1.0
        else:
            target[3] = 1.0  # 背景
        loss = F.cross_entropy(cls_center.unsqueeze(0), target.argmax().unsqueeze(0))
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 20 == 0 or step == 99:
            pred = cls_center.argmax().item()
            print(f"  step {step:3d}  loss={loss.item():.4f}  预测类别={pred}")

    print("=" * 60)
    print("演示完成 ✓  IoU、NMS、Anchor、检测头均正常运行")


if __name__ == "__main__":
    main()
