import torch


def compute_iou(boxes1, boxes2):
    """
    计算两组框两两之间的 IoU

    参数:
        boxes1: (N, 4) xyxy 格式
        boxes2: (M, 4) xyxy 格式

    返回:
        (N, M) IoU 矩阵
    """
    lt = torch.max(boxes1[:, None, :2], boxes2[None, :, :2])
    rb = torch.min(boxes1[:, None, 2:], boxes2[None, :, 2:])

    inter = (rb - lt).clamp(min=0).prod(dim=-1)

    area1 = (boxes1[:, 2] - boxes1[:, 0]) * (boxes1[:, 3] - boxes1[:, 1])
    area2 = (boxes2[:, 2] - boxes2[:, 0]) * (boxes2[:, 3] - boxes2[:, 1])

    union = area1[:, None] + area2[None, :] - inter

    return inter / union.clamp(min=1e-6)


def compute_iou_xywh(box1, box2):
    """
    计算 xywh 格式的 IoU（中心坐标+宽高）

    参数:
        box1, box2: (x, y, w, h) 中心坐标格式

    返回:
        IoU 值
    """
    x1 = box1[0] - box1[2] / 2
    y1 = box1[1] - box1[3] / 2
    x2 = box1[0] + box1[2] / 2
    y2 = box1[1] + box1[3] / 2

    x3 = box2[0] - box2[2] / 2
    y3 = box2[1] - box2[3] / 2
    x4 = box2[0] + box2[2] / 2
    y4 = box2[1] + box2[3] / 2

    lt = torch.tensor([max(x1, x3), max(y1, y3)])
    rb = torch.tensor([min(x2, x4), min(y2, y4)])

    inter = max(0, rb[0] - lt[0]) * max(0, rb[1] - lt[1])

    area1 = (x2 - x1) * (y2 - y1)
    area2 = (x4 - x3) * (y4 - y3)
    union = area1 + area2 - inter

    return inter / max(union, 1e-6)


def demo_iou():
    """演示 IoU 计算"""
    print("=" * 60)
    print("IoU (交并比) 计算演示")
    print("=" * 60)

    # 完全重叠
    box1 = torch.tensor([[10., 10., 50., 50.]])
    box2 = torch.tensor([[10., 10., 50., 50.]])
    iou = compute_iou(box1, box2)
    print(f"\n1. 完全重叠: IoU = {iou.item():.4f} (预期: 1.0)")

    # 部分重叠
    box1 = torch.tensor([[10., 10., 50., 50.]])
    box2 = torch.tensor([[30., 30., 70., 70.]])
    iou = compute_iou(box1, box2)
    print(f"2. 部分重叠: IoU = {iou.item():.4f}")

    # 不重叠
    box1 = torch.tensor([[10., 10., 30., 30.]])
    box2 = torch.tensor([[50., 50., 70., 70.]])
    iou = compute_iou(box1, box2)
    print(f"3. 不重叠:   IoU = {iou.item():.4f} (预期: 0.0)")

    # 批量计算
    print(f"\n4. 批量计算 (3×2):")
    boxes1 = torch.tensor([
        [10., 10., 50., 50.],
        [20., 20., 60., 60.],
        [30., 30., 70., 70.],
    ])
    boxes2 = torch.tensor([
        [15., 15., 55., 55.],
        [25., 25., 65., 65.],
    ])
    iou_matrix = compute_iou(boxes1, boxes2)
    print(f"   IoU 矩阵:\n{iou_matrix}")

    # xywh 格式
    print(f"\n5. xywh 格式 IoU:")
    box_a = torch.tensor([30., 30., 40., 40.])
    box_b = torch.tensor([40., 40., 40., 40.])
    iou_xywh = compute_iou_xywh(box_a, box_b)
    print(f"   IoU = {iou_xywh.item():.4f}")


if __name__ == "__main__":
    demo_iou()