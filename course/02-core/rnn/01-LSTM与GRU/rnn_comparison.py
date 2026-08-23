import torch
import torch.nn as nn


class RNNClassifier(nn.Module):
    """基础 RNN 分类器"""

    def __init__(self, input_size, hidden_size, num_classes):
        super().__init__()
        self.rnn = nn.RNN(input_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        out, h_n = self.rnn(x)
        return self.fc(h_n[-1])


class LSTMClassifier(nn.Module):
    """LSTM 分类器"""

    def __init__(self, input_size, hidden_size, num_classes):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        out, (h_n, _) = self.lstm(x)
        return self.fc(h_n[-1])


class GRUClassifier(nn.Module):
    """GRU 分类器"""

    def __init__(self, input_size, hidden_size, num_classes):
        super().__init__()
        self.gru = nn.GRU(input_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        out, h_n = self.gru(x)
        return self.fc(h_n[-1])


def compare_models():
    """对比 RNN/LSTM/GRU 在序列分类任务上的表现"""
    print("=" * 60)
    print("RNN / LSTM / GRU 对比")
    print("=" * 60)

    torch.manual_seed(42)
    input_size, hidden_size, num_classes = 10, 32, 3
    seq_len = 8
    batch_size = 32
    n_epochs = 30

    X = torch.randn(200, seq_len, input_size)
    y = torch.randint(0, num_classes, (200,))

    models = {
        "RNN": RNNClassifier(input_size, hidden_size, num_classes),
        "LSTM": LSTMClassifier(input_size, hidden_size, num_classes),
        "GRU": GRUClassifier(input_size, hidden_size, num_classes),
    }

    results = {}
    for name, model in models.items():
        torch.manual_seed(42)
        model = models[name]
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        criterion = nn.CrossEntropyLoss()

        losses = []
        for epoch in range(n_epochs):
            optimizer.zero_grad()
            logits = model(X)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())

        with torch.no_grad():
            preds = logits.argmax(dim=1)
            acc = (preds == y).float().mean().item()

        total_params = sum(p.numel() for p in model.parameters())
        results[name] = {"loss": losses[-1], "acc": acc, "params": total_params}

        print(f"\n  {name}:")
        print(f"    最终损失: {losses[-1]:.4f}")
        print(f"    准确率: {acc:.4f}")
        print(f"    参数量: {total_params:,}")

    print("\n" + "-" * 60)
    print("对比总结:")
    print("-" * 60)
    for name, res in results.items():
        print(f"  {name:<6}: 准确率={res['acc']:.4f}, 参数量={res['params']:,}")


def demo_long_range():
    """演示 RNN/LSTM 在长依赖任务上的差异"""
    print("\n" + "=" * 60)
    print("长依赖任务对比")
    print("=" * 60)

    torch.manual_seed(42)

    seq_len = 20
    input_size = 5
    hidden_size = 32

    # 任务: 序列第 1 个元素决定标签
    X = torch.randn(100, seq_len, input_size)
    y = (X[:, 0, 0] > 0).long()

    models = {
        "RNN": RNNClassifier(input_size, hidden_size, 2),
        "LSTM": LSTMClassifier(input_size, hidden_size, 2),
        "GRU": GRUClassifier(input_size, hidden_size, 2),
    }

    for name, model in models.items():
        torch.manual_seed(42)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        criterion = nn.CrossEntropyLoss()

        for epoch in range(50):
            optimizer.zero_grad()
            logits = model(X)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

        with torch.no_grad():
            preds = logits.argmax(dim=1)
            acc = (preds == y).float().mean().item()

        print(f"  {name}: 长依赖准确率 = {acc:.4f}")


if __name__ == "__main__":
    compare_models()
    demo_long_range()