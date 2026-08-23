import torch
from iou import compute_iou


def nms(boxes, scores, iou_threshold=0.5):
    """
    非极大值抑制 (NMS)

    参数:
        boxes: (N, 4) xyxy 格式
        scores: (N,) 置信度分数
        iou_threshold: IoU 阈值

    返回:
        保留的索引
    """
    order = scores.argsort(descending=True)
    keep = []

    while order.numel() > 0:
        i = order[0].item()
        keep.append(i)

        if order.numel() == 1:
            break

        remaining = order[1:]
        ious = compute_iou(boxes[i:i+1], boxes[remaining])[0]
        order = remaining[ious <= iou_threshold]

    return torch.tensor(keep, dtype=torch.long)


def nms_per_class(boxes, scores, class_labels, iou_threshold=0.5):
    """
    按类别分别执行 NMS
    """
    keep_indices = []
    unique_classes = class_labels.unique()

    for cls in unique_classes:
        cls_mask = class_labels == cls
        cls_boxes = boxes[cls_mask]
        cls_scores = scores[cls_mask]
        cls_indices = torch.where(cls_mask)[0]

        cls_keep = nms(cls_boxes, cls_scores, iou_threshold)
        keep_indices.extend(cls_indices[cls_keep].tolist())

    return torch.tensor(keep_indices, dtype=torch.long)


def demo_nms():
    """演示 NMS 算法"""
    print("=" * 60)
    print("非极大值抑制 (NMS) 演示")
    print("=" * 60)

    # 模拟检测结果
    boxes = torch.tensor([
        [10., 10., 50., 50.],   # 高置信度
        [12., 12., 52., 52.],   # 与第一个高度重叠
        [100., 100., 150., 150.],  # 不重叠
        [11., 11., 51., 51.],   # 与第一个高度重叠
        [200., 200., 250., 250.],  # 不重叠
    ])
    scores = torch.tensor([0.95, 0.80, 0.90, 0.70, 0.85])

    print(f"\n输入 {len(boxes)} 个检测框:")
    for i, (box, score) in enumerate(zip(boxes, scores)):
        print(f"  框{i}: {box.tolist()}, 得分={score:.2f}")

    # 执行 NMS
    keep = nms(boxes, scores, iou_threshold=0.5)
    print(f"\nNMS 后保留 {len(keep)} 个框:")
    for idx in keep:
        print(f"  框{idx.item()}: {boxes[idx].tolist()}, 得分={scores[idx].item():.2f}")

    # 按类别 NMS
    print("\n按类别 NMS:")
    class_labels = torch.tensor([0, 0, 1, 0, 1])
    keep_per_class = nms_per_class(boxes, scores, class_labels, iou_threshold=0.5)
    print(f"  保留 {len(keep_per_class)} 个框:")
    for idx in keep_per_class:
        print(f"  框{idx.item()}: {boxes[idx].tolist()}, 类别={class_labels[idx].item()}, 得分={scores[idx].item():.2f}")

    # 不同阈值的影响
    print("\n不同 IoU 阈值的影响:")
    for threshold in [0.3, 0.5, 0.7, 0.9]:
        keep_t = nms(boxes, scores, iou_threshold=threshold)
        print(f"  threshold={threshold}: 保留 {len(keep_t)} 个框")


if __name__ == "__main__":
    demo_nms()