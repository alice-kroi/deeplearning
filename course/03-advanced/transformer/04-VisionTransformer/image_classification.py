import torch
import torch.nn as nn
import torch.optim as optim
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
from vit import ViT


def generate_synthetic_images(num_samples=300, img_size=28, num_classes=3):
    images = []
    labels = []
    for _ in range(num_samples):
        label = torch.randint(0, num_classes, (1,)).item()
        img = torch.zeros(1, img_size, img_size)
        if label == 0:
            center = (torch.randint(5, 23, (1,)).item(), torch.randint(5, 23, (1,)).item())
            radius = torch.randint(3, 6, (1,)).item()
            for i in range(img_size):
                for j in range(img_size):
                    if (i - center[0]) ** 2 + (j - center[1]) ** 2 <= radius ** 2:
                        img[0, i, j] = 1.0
        elif label == 1:
            x1, y1 = torch.randint(2, 10, (1,)).item(), torch.randint(2, 10, (1,)).item()
            x2, y2 = x1 + torch.randint(5, 10, (1,)).item(), y1 + torch.randint(5, 10, (1,)).item()
            x2 = min(x2, img_size - 1)
            y2 = min(y2, img_size - 1)
            img[0, x1:x2, y1:y2] = 1.0
        else:
            for _ in range(5):
                x, y = torch.randint(0, img_size, (1,)).item(), torch.randint(0, img_size, (1,)).item()
                img[0, x, y] = 1.0
        images.append(img)
        labels.append(label)
    return torch.stack(images), torch.tensor(labels)


def train_vit():
    print("=== ViT 图像分类演示 ===")
    img_size, patch_size, in_channels = 28, 7, 1
    num_classes = 3
    embed_dim, num_heads, depth = 16, 4, 2
    model = ViT(img_size, patch_size, in_channels, num_classes,
                embed_dim, num_heads, depth)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"模型参数量: {total_params:,}")

    images, labels = generate_synthetic_images(300, img_size, num_classes)
    print(f"数据集大小: {len(images)}")
    print(f"类别分布: {[int((labels == i).sum()) for i in range(num_classes)]}")

    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()

    losses = []
    model.train()
    for epoch in range(30):
        perm = torch.randperm(len(images))
        total_loss = 0.0
        for i in range(0, len(images), 32):
            idx = perm[i:i+32]
            batch_x, batch_y = images[idx], labels[idx]
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        avg_loss = total_loss / (len(images) // 32)
        losses.append(avg_loss)
        if (epoch + 1) % 10 == 0:
            model.eval()
            with torch.no_grad():
                logits = model(images)
                acc = (logits.argmax(dim=-1) == labels).float().mean().item()
            model.train()
            print(f"  Epoch {epoch + 1}, Loss: {avg_loss:.4f}, 准确率: {acc:.2%}")

    if HAS_MPL:
        plt.figure(figsize=(8, 4))
        plt.plot(losses, 'b-', label='Training Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('ViT 训练曲线')
        plt.legend()
        plt.grid(True)
        plt.savefig('vit_training_loss.png', dpi=100, bbox_inches='tight')
        print("\n  训练曲线已保存: vit_training_loss.png")
        plt.close()


if __name__ == "__main__":
    train_vit()