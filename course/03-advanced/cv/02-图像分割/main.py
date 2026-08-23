import torch
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from unet import UNet
from dice_loss import dice_loss, dice_coefficient
from segmentation_demo import train_segmentation


def main():
    print("=" * 60)
    print("  图像分割 — 完整演示")
    print("=" * 60)
    print("\n【1】U-Net 架构")
    print("=" * 60)
    model = UNet(1, 3)
    x = torch.randn(2, 1, 32, 32)
    logits = model(x)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  参数量: {total_params:,}")
    print(f"  输入: {list(x.shape)}, 输出: {list(logits.shape)}")

    print("\n【2】Dice 损失")
    print("=" * 60)
    logits = torch.randn(2, 3, 32, 32)
    target = torch.randint(0, 3, (2, 32, 32))
    loss = dice_loss(logits, target, 3)
    dice = dice_coefficient(logits, target, 3)
    print(f"  Dice Loss: {loss.item():.4f}, Dice: {dice.item():.4f}")

    print("\n【3】分割训练")
    print("=" * 60)
    train_segmentation()

    print("\n" + "=" * 60)
    print("  所有演示完成！")
    print("=" * 60)


if __name__ == "__main__":
    main()