import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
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
from unet import UNet
from dice_loss import dice_loss, dice_coefficient


def generate_synthetic_segmentation_data(num_samples=200, img_size=32):
    images = []
    masks = []
    for _ in range(num_samples):
        img = torch.zeros(1, img_size, img_size)
        mask = torch.zeros(img_size, img_size, dtype=torch.long)
        center = (torch.randint(8, 24, (1,)).item(), torch.randint(8, 24, (1,)).item())
        radius = torch.randint(4, 8, (1,)).item()
        for i in range(img_size):
            for j in range(img_size):
                if (i - center[0]) ** 2 + (j - center[1]) ** 2 <= radius ** 2:
                    img[0, i, j] = 1.0
                    mask[i, j] = 1
        images.append(img)
        masks.append(mask)
    return torch.stack(images), torch.stack(masks)


def train_segmentation():
    print("=== 图像分割演示 ===")
    img_size = 32
    num_classes = 2
    model = UNet(1, num_classes, base=16)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"模型参数量: {total_params:,}")

    images, masks = generate_synthetic_segmentation_data(200, img_size)
    print(f"数据集大小: {len(images)}")

    optimizer = optim.Adam(model.parameters(), lr=0.001)
    losses = []
    model.train()
    for epoch in range(30):
        perm = torch.randperm(len(images))
        total_loss = 0.0
        for i in range(0, len(images), 16):
            idx = perm[i:i+16]
            batch_x, batch_y = images[idx], masks[idx]
            logits = model(batch_x)
            loss = dice_loss(logits, batch_y, num_classes)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        avg_loss = total_loss / (len(images) // 16)
        losses.append(avg_loss)
        if (epoch + 1) % 10 == 0:
            model.eval()
            with torch.no_grad():
                logits = model(images)
                dice = dice_coefficient(logits, masks, num_classes)
            model.train()
            print(f"  Epoch {epoch + 1}, Loss: {avg_loss:.4f}, Dice: {dice:.4f}")

    if HAS_MPL:
        plt.figure(figsize=(8, 4))
        plt.plot(losses, 'b-')
        plt.xlabel('Epoch')
        plt.ylabel('Dice Loss')
        plt.title('U-Net 训练曲线')
        plt.grid(True)
        plt.savefig('unet_training_loss.png', dpi=100, bbox_inches='tight')
        print("\n  训练曲线已保存: unet_training_loss.png")
        plt.close()


if __name__ == "__main__":
    train_segmentation()