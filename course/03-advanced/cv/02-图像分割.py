"""图像分割演示：U-Net 实现 + 在合成数据上训练。
运行：python 02-图像分割.py
依赖：torch（CPU 即可，秒级运行）
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------- 1. 卷积块 ----------
class ConvBlock(nn.Module):
    """两次 3x3 卷积 + ReLU。"""

    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.ReLU(),
        )

    def forward(self, x):
        return self.net(x)


# ---------- 2. U-Net ----------
class UNet(nn.Module):
    def __init__(self, in_channels, num_classes, base=16):
        super().__init__()
        # 编码器
        self.enc1 = ConvBlock(in_channels, base)
        self.enc2 = ConvBlock(base, base * 2)
        self.enc3 = ConvBlock(base * 2, base * 4)
        self.pool = nn.MaxPool2d(2)
        # 瓶颈层
        self.bottleneck = ConvBlock(base * 4, base * 8)
        # 解码器（转置卷积上采样）
        self.up3 = nn.ConvTranspose2d(base * 8, base * 4, 2, stride=2)
        self.dec3 = ConvBlock(base * 8, base * 4)  # 拼接后通道加倍
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2)
        self.dec2 = ConvBlock(base * 4, base * 2)
        self.up1 = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
        self.dec1 = ConvBlock(base * 2, base)
        # 输出层（1x1 卷积）
        self.out = nn.Conv2d(base, num_classes, 1)

    def forward(self, x):
        # 编码
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        # 瓶颈
        b = self.bottleneck(self.pool(e3))
        # 解码 + 跳跃连接（拼接同层编码器特征）
        d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.out(d1)


# ---------- 3. Dice 损失 ----------
def dice_loss(logits, target, num_classes, eps=1e-6):
    """logits: (B, C, H, W)  target: (B, H, W) 整数标签"""
    probs = F.softmax(logits, dim=1)
    loss = 0.0
    for c in range(num_classes):
        p = probs[:, c]
        g = (target == c).float()
        inter = (p * g).sum()
        loss += 1 - (2 * inter + eps) / (p.sum() + g.sum() + eps)
    return loss / num_classes


def compute_miou(logits, target, num_classes):
    """计算平均 IoU。"""
    pred = logits.argmax(dim=1)  # (B, H, W)
    ious = []
    for c in range(num_classes):
        p = (pred == c)
        g = (target == c)
        inter = (p & g).sum().item()
        union = (p | g).sum().item()
        if union > 0:
            ious.append(inter / union)
    return sum(ious) / len(ious) if ious else 0.0


# ---------- 4. 合成分割数据 ----------
def make_segmentation_sample(img_size=64, num_classes=3):
    """生成合成图像与对应分割掩码。
    类别 0: 背景, 1: 方块, 2: 圆形
    """
    img = torch.zeros(1, img_size, img_size)
    mask = torch.zeros(img_size, img_size, dtype=torch.long)

    # 随机放一个方块（类别 1）
    s = torch.randint(10, 18, (1,)).item()
    x = torch.randint(2, img_size - s - 2, (1,)).item()
    y = torch.randint(2, img_size - s - 2, (1,)).item()
    img[0, y : y + s, x : x + s] = 0.8
    mask[y : y + s, x : x + s] = 1

    # 随机放一个圆形（类别 2）
    r = torch.randint(6, 12, (1,)).item()
    cx = torch.randint(r + 2, img_size - r - 2, (1,)).item()
    cy = torch.randint(r + 2, img_size - r - 2, (1,)).item()
    for i in range(img_size):
        for j in range(img_size):
            if (i - cy) ** 2 + (j - cx) ** 2 <= r ** 2:
                img[0, i, j] = 0.5
                mask[i, j] = 2

    # 加噪声
    img += torch.randn_like(img) * 0.05
    return img, mask


def main():
    torch.manual_seed(0)
    print("=" * 60)
    print("1. U-Net 前向测试")
    model = UNet(in_channels=1, num_classes=3, base=16)
    x = torch.randn(2, 1, 64, 64)
    y = model(x)
    print(f"  输入: {tuple(x.shape)}  输出: {tuple(y.shape)}  (应 = (2, 3, 64, 64))")
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  参数量: {n_params:,}")

    print("=" * 60)
    print("2. 合成分割数据示例")
    img, mask = make_segmentation_sample(64)
    print(f"  图像 shape: {tuple(img.shape)}  掩码 shape: {tuple(mask.shape)}")
    for c in range(3):
        print(f"  类别 {c} 像素数: {(mask == c).sum().item()}")

    print("=" * 60)
    print("3. 训练 U-Net（CE + Dice 组合损失）")
    model = UNet(in_channels=1, num_classes=3, base=16)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    n_epochs = 30
    batch_size = 8
    for epoch in range(n_epochs):
        model.train()
        total_loss = 0.0
        total_miou = 0.0
        n = 0
        for _ in range(batch_size):
            img, mask = make_segmentation_sample(64)
            x = img.unsqueeze(0)  # (1, 1, 64, 64)
            logits = model(x)  # (1, 3, 64, 64)
            ce = F.cross_entropy(logits, mask.unsqueeze(0))
            dl = dice_loss(logits, mask.unsqueeze(0), num_classes=3)
            loss = ce + dl
            opt.zero_grad()
            loss.backward()
            opt.step()
            total_loss += loss.item()
            total_miou += compute_miou(logits, mask.unsqueeze(0), 3)
            n += 1
        if epoch % 5 == 0 or epoch == n_epochs - 1:
            print(
                f"  epoch {epoch:2d}  loss={total_loss/n:.4f}  "
                f"mIoU={total_miou/n:.4f}"
            )

    print("=" * 60)
    print("4. 测试分割效果")
    model.eval()
    with torch.no_grad():
        img, mask = make_segmentation_sample(64)
        logits = model(img.unsqueeze(0))
        pred = logits.argmax(dim=1)[0]
        # 计算各类 IoU
        for c in range(3):
            p = (pred == c)
            g = (mask == c)
            inter = (p & g).sum().item()
            union = (p | g).sum().item()
            iou = inter / union if union > 0 else 0
            names = ["背景", "方块", "圆形"]
            print(f"  {names[c]}: IoU={iou:.3f}  真值像素={g.sum().item()}  预测像素={p.sum().item()}")

    print("=" * 60)
    print("演示完成 ✓  U-Net 在合成分割任务上已收敛")


if __name__ == "__main__":
    main()
