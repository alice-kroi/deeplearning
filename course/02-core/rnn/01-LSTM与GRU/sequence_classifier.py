import torch
import torch.nn as nn


class SequenceClassifier(nn.Module):
    """
    序列分类器

    使用 LSTM 编码序列，取最后时刻输出做分类
    """

    def __init__(self, input_size, hidden_size, num_classes, num_layers=1, bidirectional=False):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size, hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=bidirectional,
        )
        fc_input = hidden_size * (2 if bidirectional else 1)
        self.fc = nn.Sequential(
            nn.Linear(fc_input, fc_input // 2),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(fc_input // 2, num_classes),
        )

    def forward(self, x, lengths=None):
        if lengths is not None:
            packed = nn.utils.rnn.pack_padded_sequence(
                x, lengths.cpu(), batch_first=True, enforce_sorted=False
            )
            output, (h_n, _) = self.lstm(packed)
        else:
            output, (h_n, _) = self.lstm(x)

        if self.lstm.bidirectional:
            h_n = torch.cat([h_n[-2], h_n[-1]], dim=-1)
        else:
            h_n = h_n[-1]

        return self.fc(h_n)


class BiLSTMClassifier(nn.Module):
    """双向 LSTM 分类器"""

    def __init__(self, input_size, hidden_size, num_classes):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size, hidden_size,
            batch_first=True,
            bidirectional=True,
        )
        self.fc = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_size, num_classes),
        )

    def forward(self, x):
        output, (h_n, _) = self.lstm(x)
        h_forward = h_n[0]
        h_backward = h_n[1]
        h = torch.cat([h_forward, h_backward], dim=-1)
        return self.fc(h)


def train_sequence_classifier():
    """训练序列分类器"""
    print("=" * 60)
    print("序列分类任务演示")
    print("=" * 60)

    torch.manual_seed(42)

    input_size, hidden_size, num_classes = 10, 32, 3
    seq_len = 10

    X = torch.randn(300, seq_len, input_size)
    y = torch.randint(0, num_classes, (300,))

    # 划分训练/验证集
    X_train, X_val = X[:240], X[240:]
    y_train, y_val = y[:240], y[240:]

    model = SequenceClassifier(input_size, hidden_size, num_classes)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    criterion = nn.CrossEntropyLoss()

    print(f"\n模型结构:\n{model}")
    print(f"\n开始训练 (50 epochs)...")

    for epoch in range(50):
        model.train()
        optimizer.zero_grad()
        logits = model(X_train)
        loss = criterion(logits, y_train)
        loss.backward()
        optimizer.step()

        if (epoch + 1) % 10 == 0:
            model.eval()
            with torch.no_grad():
                logits_val = model(X_val)
                preds = logits_val.argmax(dim=1)
                acc = (preds == y_val).float().mean().item()
            print(f"  Epoch {epoch+1}: loss={loss.item():.4f}, val_acc={acc:.4f}")

    # 双向 LSTM
    print("\n双向 LSTM 分类器:")
    model_bi = BiLSTMClassifier(input_size, hidden_size, num_classes)
    optimizer_bi = torch.optim.Adam(model_bi.parameters(), lr=0.01)

    for epoch in range(50):
        model_bi.train()
        optimizer_bi.zero_grad()
        logits = model_bi(X_train)
        loss = criterion(logits, y_train)
        loss.backward()
        optimizer_bi.step()

        if (epoch + 1) % 25 == 0:
            model_bi.eval()
            with torch.no_grad():
                logits_val = model_bi(X_val)
                preds = logits_val.argmax(dim=1)
                acc = (preds == y_val).float().mean().item()
            print(f"  Epoch {epoch+1}: loss={loss.item():.4f}, val_acc={acc:.4f}")


if __name__ == "__main__":
    train_sequence_classifier()