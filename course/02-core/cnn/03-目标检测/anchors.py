import torch


def generate_anchor_scales(grid_size, scales, aspect_ratios):
    """
    生成多尺度 Anchor

    参数:
        grid_size: 特征图尺寸 (H, W)
        scales: 尺度列表
        aspect_ratios: 长宽比列表

    返回:
        anchors: (H*W*num_anchors, 4) xywh 格式
    """
    H, W = grid_size
    anchors = []

    for y in range(H):
        for x in range(W):
            cx = (x + 0.5) / W
            cy = (y + 0.5) / H

            for scale in scales:
                for ratio in aspect_ratios:
                    w = scale * torch.sqrt(torch.tensor(ratio))
                    h = scale / torch.sqrt(torch.tensor(ratio))
                    anchors.append([cx, cy, w.item(), h.item()])

    return torch.tensor(anchors)


def generate_default_boxes(feature_maps, scales, aspect_ratios):
    """
    生成多尺度默认框 (SSD 风格)

    参数:
        feature_maps: 各层特征图尺寸列表 [(H1, W1), (H2, W2), ...]
        scales: 各层对应的尺度
        aspect_ratios: 各层的长宽比列表

    返回:
        所有默认框 (total_boxes, 4) xywh 格式
    """
    all_boxes = []

    for (H, W), scale, ratios in zip(feature_maps, scales, aspect_ratios):
        boxes = []
        for y in range(H):
            for x in range(W):
                cx = (x + 0.5) / W
                cy = (y + 0.5) / H

                for ratio in ratios:
                    w = scale * torch.sqrt(torch.tensor(ratio))
                    h = scale / torch.sqrt(torch.tensor(ratio))
                    boxes.append([cx, cy, w.item(), h.item()])

        all_boxes.append(torch.tensor(boxes))

    return torch.cat(all_boxes, dim=0)


def match_anchors(anchors, gt_boxes, iou_threshold=0.5):
    """
    将 Anchor 与真实框匹配

    参数:
        anchors: (A, 4) xywh 格式
        gt_boxes: (G, 4) xyxy 格式
        iou_threshold: 匹配阈值

    返回:
        labels: (A,) 每个 anchor 的标签，-1 表示背景
        targets: (A, 4) 每个 anchor 的目标框
    """
    from iou import compute_iou

    # 将 anchor 转换为 xyxy
    anchor_xyxy = torch.zeros_like(anchors)
    anchor_xyxy[:, 0] = anchors[:, 0] - anchors[:, 2] / 2
    anchor_xyxy[:, 1] = anchors[:, 1] - anchors[:, 3] / 2
    anchor_xyxy[:, 2] = anchors[:, 0] + anchors[:, 2] / 2
    anchor_xyxy[:, 3] = anchors[:, 1] + anchors[:, 3] / 2

    iou_matrix = compute_iou(anchor_xyxy, gt_boxes)

    max_ious, best_gt_idx = iou_matrix.max(dim=1)

    labels = torch.where(max_ious >= iou_threshold, 1, -1)
    labels[max_ious < 0.1] = 0

    targets = gt_boxes[best_gt_idx]

    return labels, targets


def demo_anchors():
    """演示 Anchor 生成"""
    print("=" * 60)
    print("Anchor 机制演示")
    print("=" * 60)

    # 单尺度 Anchor
    print("\n1. 单尺度 Anchor (4×4 网格):")
    anchors = generate_anchor_scales(
        grid_size=(4, 4),
        scales=[0.2],
        aspect_ratios=[0.5, 1.0, 2.0],
    )
    print(f"   Anchor 数量: {len(anchors)} (4×4×3)")
    print(f"   第一个 anchor: {anchors[0]} (cx, cy, w, h)")

    # 多尺度默认框
    print("\n2. 多尺度默认框 (SSD 风格):")
    feature_maps = [(8, 8), (4, 4), (2, 2)]
    scales = [0.1, 0.3, 0.5]
    aspect_ratios = [[1.0, 2.0, 0.5], [1.0, 2.0], [1.0]]

    default_boxes = generate_default_boxes(feature_maps, scales, aspect_ratios)
    print(f"   默认框总数: {len(default_boxes)}")

    # Anchor 匹配
    print("\n3. Anchor 与 GT 匹配:")
    anchors_small = generate_anchor_scales(
        grid_size=(2, 2),
        scales=[0.3],
        aspect_ratios=[1.0],
    )
    gt_boxes = torch.tensor([
        [0.2, 0.2, 0.6, 0.6],
        [0.7, 0.7, 0.9, 0.9],
    ])
    labels, targets = match_anchors(anchors_small, gt_boxes, iou_threshold=0.5)
    print(f"   Anchor 标签分布: 正样本={(labels==1).sum().item()}, "
          f"背景={(labels==0).sum().item()}, 忽略={(labels==-1).sum().item()}")


if __name__ == "__main__":
    demo_anchors()