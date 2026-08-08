"""
03-目标检测.py
==============
本脚本演示：
1. IoU 计算（两两框之间的交并比）
2. NMS（非极大值抑制）从零实现
3. 边界框编码/解码（xyxy ↔ xywh ↔ 相对 anchor 偏移）
4. 简化版"网格检测头"在合成数据上的前向 + NMS 后处理
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# 一、IoU 计算
# ============================================================
def compute_iou(boxes1, boxes2):
    """
    计算两组框两两之间的 IoU
    boxes1: (N, 4) xyxy
    boxes2: (M, 4) xyxy
    返回: (N, M)
    """
    # 交集左上与右下，利用广播对齐 N×M
    lt = torch.max(boxes1[:, None, :2], boxes2[None, :, :2])  # (N, M, 2)
    rb = torch.min(boxes1[:, None, 2:], boxes2[None, :, 2:])  # (N, M, 2)
    inter_wh = (rb - lt).clamp(min=0)                          # (N, M, 2)
    inter = inter_wh.prod(dim=-1)                              # (N, M)

    area1 = (boxes1[:, 2] - boxes1[:, 0]) * (boxes1[:, 3] - boxes1[:, 1])  # (N,)
    area2 = (boxes2[:, 2] - boxes2[:, 0]) * (boxes2[:, 3] - boxes2[:, 1])  # (M,)
    union = area1[:, None] + area2[None, :] - inter
    return inter / union.clamp(min=1e-6)


def iou_demo():
    print("=" * 60)
    print("一、IoU 计算")
    print("=" * 60)
    boxes1 = torch.tensor([[10, 10, 50, 50],
                           [20, 20, 60, 60]], dtype=torch.float)
    boxes2 = torch.tensor([[30, 30, 70, 70]], dtype=torch.float)
    iou = compute_iou(boxes1, boxes2)
    print(f"boxes1: {boxes1.tolist()}")
    print(f"boxes2: {boxes2.tolist()}")
    print(f"IoU 矩阵:\n{iou}")

    # 与 torchvision 对比（如果可用）
    try:
        from torchvision.ops import box_iou
        iou_tv = box_iou(boxes1, boxes2)
        print(f"torchvision 验证差异: {(iou - iou_tv).abs().max().item():.2e}")
    except ImportError:
        print("（torchvision 不可用，跳过验证）")


# ============================================================
# 二、NMS 从零实现
# ============================================================
def nms(boxes, scores, iou_threshold=0.5):
    """
    非极大值抑制
    boxes: (N, 4) xyxy
    scores: (N,)
    返回: 保留索引 (K,)
    """
    order = scores.argsort(descending=True)
    keep = []
    while order.numel() > 0:
        i = order[0].item()
        keep.append(i)
        if order.numel() == 1:
            break
        # 计算当前框与其余框的 IoU
        iou = compute_iou(boxes[i:i + 1], boxes[order[1:]])[0]
        # 保留 IoU <= 阈值的框
        order = order[1:][iou <= iou_threshold]
    return torch.tensor(keep, dtype=torch.long)


def nms_demo():
    print("\n" + "=" * 60)
    print("二、NMS 非极大值抑制")
    print("=" * 60)
    # 模拟检测器输出：3 个框对同一物体 + 1 个独立框
    boxes = torch.tensor([
        [10, 10, 50, 50],    # 高分框
        [12, 12, 52, 52],    # 与上一个 IoU 高
        [15, 15, 55, 55],    # 与上一个 IoU 高
        [100, 100, 140, 140]  # 独立物体
    ], dtype=torch.float)
    scores = torch.tensor([0.95, 0.90, 0.85, 0.80])

    print("原始检测框:")
    for i, (b, s) in enumerate(zip(boxes, scores)):
        print(f"  [{i}] box={b.tolist()}, score={s.item():.2f}")

    for thr in [0.3, 0.5, 0.7]:
        keep = nms(boxes, scores, iou_threshold=thr)
        print(f"\nNMS 阈值={thr}, 保留索引: {keep.tolist()}")
        print(f"  保留框: {boxes[keep].tolist()}")


# ============================================================
# 三、边界框编码与解码
# ============================================================
def encode_boxes(gt_boxes, anchors):
    """
    将真实框编码为相对 anchor 的偏移
    gt_boxes, anchors: (N, 4) xyxy
    返回: (N, 4) (tx, ty, tw, th)
    """
    # 转 xywh
    g_cx = (gt_boxes[:, 0] + gt_boxes[:, 2]) / 2
    g_cy = (gt_boxes[:, 1] + gt_boxes[:, 3]) / 2
    g_w = gt_boxes[:, 2] - gt_boxes[:, 0]
    g_h = gt_boxes[:, 3] - gt_boxes[:, 1]

    a_cx = (anchors[:, 0] + anchors[:, 2]) / 2
    a_cy = (anchors[:, 1] + anchors[:, 3]) / 2
    a_w = anchors[:, 2] - anchors[:, 0]
    a_h = anchors[:, 3] - anchors[:, 1]

    tx = (g_cx - a_cx) / a_w
    ty = (g_cy - a_cy) / a_h
    tw = torch.log(g_w / a_w)
    th = torch.log(g_h / a_h)
    return torch.stack([tx, ty, tw, th], dim=1)


def decode_boxes(deltas, anchors):
    """encode 的逆操作"""
    a_cx = (anchors[:, 0] + anchors[:, 2]) / 2
    a_cy = (anchors[:, 1] + anchors[:, 3]) / 2
    a_w = anchors[:, 2] - anchors[:, 0]
    a_h = anchors[:, 3] - anchors[:, 1]

    cx = deltas[:, 0] * a_w + a_cx
    cy = deltas[:, 1] * a_h + a_cy
    w = torch.exp(deltas[:, 2]) * a_w
    h = torch.exp(deltas[:, 3]) * a_h

    x1 = cx - w / 2; y1 = cy - h / 2
    x2 = cx + w / 2; y2 = cy + h / 2
    return torch.stack([x1, y1, x2, y2], dim=1)


def box_coding_demo():
    print("\n" + "=" * 60)
    print("三、边界框编码 / 解码")
    print("=" * 60)
    anchors = torch.tensor([[10, 10, 50, 50],
                            [20, 20, 60, 60]], dtype=torch.float)
    gt = torch.tensor([[15, 15, 55, 55],
                       [25, 25, 65, 65]], dtype=torch.float)
    deltas = encode_boxes(gt, anchors)
    print(f"anchors: {anchors.tolist()}")
    print(f"gt:      {gt.tolist()}")
    print(f"deltas:  {deltas.tolist()}")
    recovered = decode_boxes(deltas, anchors)
    print(f"解码还原: {recovered.tolist()}")
    print(f"编码-解码 最大误差: {(recovered - gt).abs().max().item():.2e}")


# ============================================================
# 四、简化版"网格检测头"
# ============================================================
class TinyDetectionHead(nn.Module):
    """
    简化 YOLO 风格检测头
    - 输入: 特征图 (B, C, S, S)
    - 输出: 每个网格预测 1 个框 + 1 个类别置信度
    - 张量: (B, S, S, 5)  [x1, y1, x2, y2, conf]
    """

    def __init__(self, in_ch, S=8, num_classes=1):
        super().__init__()
        self.S = S
        self.head = nn.Conv2d(in_ch, 5 + num_classes, kernel_size=1)
        # 生成网格中心坐标
        ys, xs = torch.meshgrid(torch.arange(S), torch.arange(S), indexing="ij")
        # 每个 cell 对应到原图的相对中心 (0~1)
        self.register_buffer("grid_x", xs.float() / S)
        self.register_buffer("grid_y", ys.float() / S)

    def forward(self, feat):
        B = feat.size(0)
        out = self.head(feat)                 # (B, 6, S, S)
        out = out.permute(0, 2, 3, 1)          # (B, S, S, 6)
        # 前 4 维作为相对于 cell 中心的偏移（用 sigmoid 限制在 0~1）
        box_offset = torch.sigmoid(out[..., :4])
        conf = torch.sigmoid(out[..., 4])
        cls_logits = out[..., 5:]
        # 解码为相对坐标（0~1 范围）
        x1 = self.grid_x - box_offset[..., 0] * 0.5
        y1 = self.grid_y - box_offset[..., 1] * 0.5
        x2 = self.grid_x + box_offset[..., 2] * 0.5
        y2 = self.grid_y + box_offset[..., 3] * 0.5
        boxes = torch.stack([x1, y1, x2, y2], dim=-1)  # (B, S, S, 4)
        return boxes, conf, cls_logits


def detection_demo():
    print("\n" + "=" * 60)
    print("四、简化检测头前向 + NMS 后处理")
    print("=" * 60)
    torch.manual_seed(0)
    feat = torch.randn(2, 32, 8, 8)  # 2 张图，8×8 特征图
    model = TinyDetectionHead(32, S=8, num_classes=1)
    boxes, conf, cls_logits = model(feat)
    print(f"特征图: {tuple(feat.shape)}")
    print(f"boxes shape: {tuple(boxes.shape)}  (B,S,S,4)")
    print(f"conf shape:  {tuple(conf.shape)}")

    # 对第一张图做后处理
    b = 0
    flat_boxes = boxes[b].reshape(-1, 4)         # (S*S, 4)
    flat_conf = conf[b].reshape(-1)              # (S*S,)
    # 只保留置信度 > 阈值的框
    mask = flat_conf > 0.5
    kept_boxes = flat_boxes[mask]
    kept_conf = flat_conf[mask]
    print(f"\n图 {b}: 阈值过滤后剩余 {len(kept_boxes)} 个框")
    if len(kept_boxes) > 0:
        keep_idx = nms(kept_boxes, kept_conf, iou_threshold=0.3)
        print(f"NMS 后保留 {len(keep_idx)} 个框")
        print(f"  最终检测框 (归一化): {kept_boxes[keep_idx].tolist()}")
        print(f"  置信度: {kept_conf[keep_idx].tolist()}")
    else:
        print("  无高置信度框（重新随机初始化可能产生不同结果）")


if __name__ == "__main__":
    iou_demo()
    nms_demo()
    box_coding_demo()
    detection_demo()
    print("\n全部演示完成。")
