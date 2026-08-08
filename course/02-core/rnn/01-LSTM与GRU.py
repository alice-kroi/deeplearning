"""
01-LSTM与GRU.py
================
本脚本演示：
1. nn.LSTM / nn.GRU 的基本使用与输出形状
2. 用 nn.LSTMCell 手动实现一个时间步的 LSTM 计算
3. 在合成数据上训练 LSTM 序列分类器
4. 对比 RNN / LSTM / GRU 在长依赖任务上的表现
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim


# ============================================================
# 一、LSTM / GRU 基础使用
# ============================================================
def rnn_basics():
    print("=" * 60)
    print("一、nn.LSTM / nn.GRU 基础使用")
    print("=" * 60)
    batch, seq, in_dim, hid = 4, 8, 10, 20

    # ----- LSTM -----
    lstm = nn.LSTM(in_dim, hid, num_layers=1, batch_first=True)
    x = torch.randn(batch, seq, in_dim)
    output, (h_n, c_n) = lstm(x)
    print(f"LSTM 输入: {tuple(x.shape)}")
    print(f"  output:   {tuple(output.shape)}  (B, T, H)")
    print(f"  h_n:      {tuple(h_n.shape)}    (num_layers, B, H)")
    print(f"  c_n:      {tuple(c_n.shape)}    (num_layers, B, H)")

    # ----- GRU -----
    gru = nn.GRU(in_dim, hid, num_layers=1, batch_first=True)
    output_g, h_n_g = gru(x)
    print(f"\nGRU 输入: {tuple(x.shape)}")
    print(f"  output:   {tuple(output_g.shape)}  (B, T, H)")
    print(f"  h_n:      {tuple(h_n_g.shape)}    (无 c_n)")

    # ----- 双向 LSTM -----
    bilstm = nn.LSTM(in_dim, hid, num_layers=1, batch_first=True, bidirectional=True)
    out_bi, (h_bi, c_bi) = bilstm(x)
    print(f"\n双向 LSTM output: {tuple(out_bi.shape)}  (最后一维 = 2*H)")


# ============================================================
# 二、手动 LSTMCell 计算（与 nn.LSTMCell 对比）
# ============================================================
def manual_lstm_cell_demo():
    print("\n" + "=" * 60)
    print("二、手动实现一个时间步的 LSTM")
    print("=" * 60)
    in_dim, hid = 4, 8
    cell = nn.LSTMCell(in_dim, hid)
    x = torch.randn(2, in_dim)
    h_prev = torch.zeros(2, hid)
    c_prev = torch.zeros(2, hid)

    # nn.LSTMCell
    h_n, c_n = cell(x, (h_prev, c_prev))

    # 手动复现：LSTMCell 内部把 4 个门拼接成一个 (4*H) 的线性层
    weights_ih = cell.weight_ih   # (4*H, in_dim)
    weights_hh = cell.weight_hh   # (4*H, hid)
    bias_ih = cell.bias_ih
    bias_hh = cell.bias_hh
    gates = (x @ weights_ih.t() + bias_ih +
             h_prev @ weights_hh.t() + bias_hh)
    i, f, g, o = gates.chunk(4, dim=1)
    i = torch.sigmoid(i)         # 输入门
    f = torch.sigmoid(f)         # 遗忘门
    g = torch.tanh(g)            # 候选细胞
    o = torch.sigmoid(o)         # 输出门
    c_new = f * c_prev + i * g
    h_new = o * torch.tanh(c_new)

    print(f"nn.LSTMCell 输出: {h_n[0, :3].tolist()}")
    print(f"手动计算输出:     {h_new[0, :3].tolist()}")
    print(f"最大误差: {(h_n - h_new).abs().max().item():.2e}")


# ============================================================
# 三、合成数据上的序列分类任务
# ============================================================
def make_seq_data(n=200, seq_len=10, in_dim=4, n_classes=2):
    """
    合成序列分类数据：
    标签 = 序列所有元素之和的符号
    """
    torch.manual_seed(0)
    X = torch.randn(n, seq_len, in_dim)
    # 用整个序列的和的符号作为标签（需要长依赖）
    label = (X.sum(dim=(1, 2)) > 0).long()
    return X, label


class SeqClassifier(nn.Module):
    """基于 RNN 的序列分类器"""

    def __init__(self, cell_type, in_dim, hid, num_classes):
        super().__init__()
        assert cell_type in ("RNN", "LSTM", "GRU")
        if cell_type == "RNN":
            self.rnn = nn.RNN(in_dim, hid, batch_first=True)
        elif cell_type == "LSTM":
            self.rnn = nn.LSTM(in_dim, hid, batch_first=True)
        else:
            self.rnn = nn.GRU(in_dim, hid, batch_first=True)
        self.fc = nn.Linear(hid, num_classes)
        self.cell_type = cell_type

    def forward(self, x):
        out, hidden = self.rnn(x)
        # hidden 可能是 (h_n,) 或 (h_n, c_n)
        h_last = hidden[0][-1] if isinstance(hidden, tuple) else hidden[-1]
        return self.fc(h_last)


def train_classifier(cell_type, X, y, epochs=30, lr=0.01):
    """训练一个分类器并返回损失历史"""
    torch.manual_seed(0)
    model = SeqClassifier(cell_type, X.size(-1), 16, 2)
    opt = optim.Adam(model.parameters(), lr=lr)
    losses = []
    for epoch in range(epochs):
        opt.zero_grad()
        logits = model(X)
        loss = F.cross_entropy(logits, y)
        loss.backward()
        # 梯度裁剪（防止 RNN 梯度爆炸）
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        opt.step()
        losses.append(loss.item())
    acc = (model(X).argmax(1) == y).float().mean().item()
    return losses, acc


def classifier_compare():
    print("\n" + "=" * 60)
    print("三、RNN / LSTM / GRU 序列分类对比")
    print("=" * 60)
    X, y = make_seq_data(200, seq_len=10, in_dim=4, n_classes=2)
    n_train = 160
    Xtr, ytr = X[:n_train], y[:n_train]
    Xte, yte = X[n_train:], y[n_train:]

    for cell in ["RNN", "LSTM", "GRU"]:
        losses, acc = train_classifier(cell, Xtr, ytr, epochs=30)
        # 在测试集上评估
        model = SeqClassifier(cell, X.size(-1), 16, 2)
        # 重新训练以得到最终模型（简化演示）
        opt = optim.Adam(model.parameters(), lr=0.01)
        for _ in range(30):
            opt.zero_grad()
            F.cross_entropy(model(Xtr), ytr).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        test_acc = (model(Xte).argmax(1) == yte).float().mean().item()
        print(f"\n[{cell}]")
        print(f"  初始 loss={losses[0]:.4f}, 最终 loss={losses[-1]:.4f}")
        print(f"  训练精度={acc:.3f}, 测试精度={test_acc:.3f}")


# ============================================================
# 四、长依赖任务：序列首元素决定标签
# ============================================================
def make_long_dep_data(n=200, seq_len=20, in_dim=4):
    """标签由序列第 1 个时间步的符号决定，需长依赖"""
    torch.manual_seed(0)
    X = torch.randn(n, seq_len, in_dim)
    label = (X[:, 0, 0] > 0).long()
    return X, label


def long_dependency_demo():
    print("\n" + "=" * 60)
    print("四、长依赖任务：第 1 步决定标签")
    print("=" * 60)
    # 不同序列长度下对比 RNN vs LSTM
    for seq_len in [10, 20, 40]:
        X, y = make_long_dep_data(200, seq_len, 4)
        n_train = 160
        Xtr, ytr = X[:n_train], y[:n_train]
        Xte, yte = X[n_train:], y[n_train:]
        print(f"\n序列长度 = {seq_len}")
        for cell in ["RNN", "LSTM"]:
            torch.manual_seed(0)
            model = SeqClassifier(cell, 4, 16, 2)
            opt = optim.Adam(model.parameters(), lr=0.01)
            for _ in range(40):
                opt.zero_grad()
                F.cross_entropy(model(Xtr), ytr).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
            test_acc = (model(Xte).argmax(1) == yte).float().mean().item()
            print(f"  {cell:5s}: 测试精度={test_acc:.3f}")


if __name__ == "__main__":
    rnn_basics()
    manual_lstm_cell_demo()
    classifier_compare()
    long_dependency_demo()
    print("\n全部演示完成。")
