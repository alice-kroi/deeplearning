import torch
import torch.nn.functional as F


def dice_loss(logits, target, num_classes, eps=1e-6):
    probs = F.softmax(logits, dim=1)
    loss = 0
    for c in range(num_classes):
        p = probs[:, c]
        g = (target == c).float()
        inter = (p * g).sum()
        loss += 1 - (2 * inter + eps) / (p.sum() + g.sum() + eps)
    return loss / num_classes


def dice_coefficient(pred, target, num_classes, eps=1e-6):
    probs = F.softmax(pred, dim=1)
    pred_cls = probs.argmax(dim=1)
    total_dice = 0
    for c in range(num_classes):
        p = (pred_cls == c).float()
        g = (target == c).float()
        inter = (p * g).sum()
        dice = (2 * inter + eps) / (p.sum() + g.sum() + eps)
        total_dice += dice
    return total_dice / num_classes


if __name__ == "__main__":
    print("=== Dice 损失演示 ===")
    B, C, H, W = 2, 3, 32, 32
    logits = torch.randn(B, C, H, W)
    target = torch.randint(0, C, (B, H, W))
    loss = dice_loss(logits, target, C)
    dice = dice_coefficient(logits, target, C)
    print(f"输入: {list(logits.shape)}, 目标: {list(target.shape)}")
    print(f"Dice Loss: {loss.item():.4f}")
    print(f"Dice 系数: {dice.item():.4f}")