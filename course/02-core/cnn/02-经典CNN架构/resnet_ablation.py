import torch
import torch.nn as nn
import torch.optim as optim


class PlainBlock(nn.Module):
    """普通卷积块（无残差连接）"""

    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out)


class PlainCNN(nn.Module):
    """普通 CNN（无残差连接）"""

    def __init__(self, in_channels=3, num_classes=10, n_blocks=3):
        super().__init__()
        self.in_ch = 64
        self.conv1 = nn.Conv2d(in_channels, 64, 7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(3, stride=2, padding=1)

        blocks = []
        channels = [64, 128, 256]
        for i in range(n_blocks):
            out_ch = channels[i] if i < len(channels) else 512
            stride = 1 if i == 0 else 2
            blocks.append(PlainBlock(self.in_ch, out_ch, stride))
            self.in_ch = out_ch
        self.blocks = nn.Sequential(*blocks)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(self.in_ch, num_classes)

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.maxpool(x)
        x = self.blocks(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x


def train_model(model, train_loader, val_loader, epochs=20, lr=0.01, device="cpu"):
    """通用训练函数"""
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    history = {"train_loss": [], "val_acc": []}

    for epoch in range(epochs):
        model.train()
        train_loss = 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                logits = model(xb)
                preds = logits.argmax(dim=1)
                correct += (preds == yb).sum().item()
                total += xb.size(0)

        val_acc = correct / total
        history["train_loss"].append(train_loss / len(train_loader))
        history["val_acc"].append(val_acc)

        if (epoch + 1) % 5 == 0:
            print(f"  Epoch {epoch+1}: loss={train_loss/len(train_loader):.4f}, val_acc={val_acc:.4f}")

    return history


def compare_residual():
    """
    对比有/无残差连接的训练效果

    使用简单合成数据
    """
    print("=" * 60)
    print("ResNet 残差连接消融实验")
    print("=" * 60)

    torch.manual_seed(42)
    device = "cpu"

    # 创建合成数据集
    from torch.utils.data import DataLoader, TensorDataset

    X = torch.randn(500, 3, 32, 32)
    y = torch.randint(0, 5, (500,))
    dataset = TensorDataset(X, y)
    train_loader = DataLoader(dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(dataset, batch_size=32, shuffle=False)

    # 比较 PlainCNN vs ResNet
    from resnet import ResNet, BasicBlock

    models = {
        "PlainCNN (无残差)": PlainCNN(in_channels=3, num_classes=5, n_blocks=3),
        "ResNet-18 (有残差)": ResNet(in_channels=3, num_classes=5, resnet_type="resnet18"),
    }

    histories = {}
    for name, model in models.items():
        print(f"\n训练 {name}...")
        history = train_model(model, train_loader, val_loader, epochs=15, lr=0.01, device=device)
        histories[name] = history

    # 打印最终结果
    print("\n" + "-" * 60)
    print("最终结果对比:")
    print("-" * 60)
    for name, history in histories.items():
        print(f"  {name}:")
        print(f"    最终训练损失: {history['train_loss'][-1]:.4f}")
        print(f"    最终验证准确率: {history['val_acc'][-1]:.4f}")


if __name__ == "__main__":
    compare_residual()