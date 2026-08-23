import torch


def match_anchors_to_gt(anchors, gt_boxes, iou_threshold=0.5):
    from detection_head import bbox_iou
    num_anchors = anchors.size(0)
    num_gt = gt_boxes.size(0)
    labels = torch.zeros(num_anchors, dtype=torch.long)
    targets = torch.zeros(num_anchors, 4)

    if num_gt == 0:
        return labels, targets

    ious = bbox_iou(anchors, gt_boxes)
    best_ious, best_gt_idx = ious.max(dim=1)
    labels[best_ious < 0.4] = 0
    labels[(best_ious >= 0.4) & (best_ious < iou_threshold)] = -1
    labels[best_ious >= iou_threshold] = best_gt_idx[best_ious >= iou_threshold] + 1

    for gt_idx in range(num_gt):
        mask = best_gt_idx == gt_idx
        if mask.any():
            col = ious[:, gt_idx]
            best_iou_for_gt = col.max().item()
            best_anchor_idx = col.argmax().item()
            if best_iou_for_gt > 0:
                labels[best_anchor_idx] = gt_idx + 1

    for i in range(num_anchors):
        if labels[i] > 0:
            gt = gt_boxes[labels[i] - 1]
            cx, cy, w, h = anchors[i]
            gcx = (gt[0] + gt[2]) / 2
            gcy = (gt[1] + gt[3]) / 2
            gw = gt[2] - gt[0]
            gh = gt[3] - gt[1]
            tx = (gcx - cx) / (w + 1e-8)
            ty = (gcy - cy) / (h + 1e-8)
            tw = torch.log(gw / (w + 1e-8) + 1e-8)
            th = torch.log(gh / (h + 1e-8) + 1e-8)
            targets[i] = torch.tensor([tx, ty, tw, th])

    return labels, targets


if __name__ == "__main__":
    print("=== 目标分配演示 ===")
    from anchor_generator import generate_anchors
    anchors = generate_anchors(4, [8], ratios=[1.0], scales=[1.0])
    gt_boxes = torch.tensor([
        [10, 10, 30, 30],
        [50, 50, 70, 70],
    ], dtype=torch.float32)
    labels, targets = match_anchors_to_gt(anchors, gt_boxes)
    print(f"Anchor 数量: {len(anchors)}")
    print(f"正样本数量: {(labels > 0).sum().item()}")
    print(f"忽略样本数量: {(labels == -1).sum().item()}")
    print(f"背景样本数量: {(labels == 0).sum().item()}")