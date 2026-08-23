import torch
import torch.nn as nn


class ManualLSTMCell(nn.Module):
    """
    手动实现的 LSTM Cell

    一步 LSTM 计算，包含遗忘门、输入门、输出门
    """

    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size

        self.W_ih = nn.Parameter(torch.randn(4 * hidden_size, input_size) * 0.01)
        self.W_hh = nn.Parameter(torch.randn(4 * hidden_size, hidden_size) * 0.01)
        self.b_ih = nn.Parameter(torch.zeros(4 * hidden_size))
        self.b_hh = nn.Parameter(torch.zeros(4 * hidden_size))

    def forward(self, x, state):
        """
        参数:
            x: (batch, input_size)
            state: (h, c) 每个形状 (batch, hidden_size)

        返回:
            h_next, c_next
        """
        h_prev, c_prev = state

        gates = (x @ self.W_ih.T + self.b_ih +
                 h_prev @ self.W_hh.T + self.b_hh)

        i_gate, f_gate, g_gate, o_gate = gates.chunk(4, dim=1)

        i_gate = torch.sigmoid(i_gate)
        f_gate = torch.sigmoid(f_gate)
        g_gate = torch.tanh(g_gate)
        o_gate = torch.sigmoid(o_gate)

        c_next = f_gate * c_prev + i_gate * g_gate
        h_next = o_gate * torch.tanh(c_next)

        return h_next, c_next


class ManualLSTM(nn.Module):
    """
    手动实现的完整 LSTM

    按时间步循环处理整个序列
    """

    def __init__(self, input_size, hidden_size, num_layers=1, batch_first=True):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.batch_first = batch_first

        self.cells = nn.ModuleList()
        for layer in range(num_layers):
            layer_input = input_size if layer == 0 else hidden_size
            self.cells.append(ManualLSTMCell(layer_input, hidden_size))

    def forward(self, x, state=None):
        """
        参数:
            x: (batch, seq_len, input_size) 如果 batch_first=True
            state: (h_0, c_0) 每层形状 (num_layers, batch, hidden_size)

        返回:
            output: (batch, seq_len, hidden_size)
            (h_n, c_n): 最后时刻的隐藏状态和细胞状态
        """
        if self.batch_first:
            x = x.transpose(0, 1)

        seq_len, batch_size, _ = x.shape

        if state is None:
            h = [torch.zeros(batch_size, self.hidden_size) for _ in range(self.num_layers)]
            c = [torch.zeros(batch_size, self.hidden_size) for _ in range(self.num_layers)]
        else:
            h, c = state
            h = [h[i] for i in range(self.num_layers)]
            c = [c[i] for i in range(self.num_layers)]

        outputs = []

        for t in range(seq_len):
            x_t = x[t]
            for layer in range(self.num_layers):
                h[layer], c[layer] = self.cells[layer](x_t, (h[layer], c[layer]))
                x_t = h[layer]
            outputs.append(h[-1])

        outputs = torch.stack(outputs, dim=0)

        if self.batch_first:
            outputs = outputs.transpose(0, 1)

        h_n = torch.stack(h, dim=0)
        c_n = torch.stack(c, dim=0)

        return outputs, (h_n, c_n)


def demo_lstm():
    """演示手动 LSTM 与 nn.LSTM 的对比"""
    print("=" * 60)
    print("手动 LSTM 实现演示")
    print("=" * 60)

    input_size, hidden_size = 10, 20
    batch_size, seq_len = 4, 8

    # PyTorch 内置 LSTM
    lstm_pt = nn.LSTM(input_size, hidden_size, batch_first=True)

    # 手动 LSTM
    lstm_manual = ManualLSTM(input_size, hidden_size, batch_first=True)

    # 复制权重
    with torch.no_grad():
        lstm_manual.cells[0].W_ih.data.copy_(lstm_pt.weight_ih_l0.data)
        lstm_manual.cells[0].W_hh.data.copy_(lstm_pt.weight_hh_l0.data)
        lstm_manual.cells[0].b_ih.data.copy_(lstm_pt.bias_ih_l0.data)
        lstm_manual.cells[0].b_hh.data.copy_(lstm_pt.bias_hh_l0.data)

    x = torch.randn(batch_size, seq_len, input_size)

    # 前向传播
    out_pt, (h_pt, c_pt) = lstm_pt(x)
    out_manual, (h_manual, c_manual) = lstm_manual(x)

    # 对比结果
    out_diff = (out_pt - out_manual).abs().max().item()
    h_diff = (h_pt - h_manual).abs().max().item()
    c_diff = (c_pt - c_manual).abs().max().item()

    print(f"\n  输出差异: {out_diff:.8f}")
    print(f"  h_n 差异: {h_diff:.8f}")
    print(f"  c_n 差异: {c_diff:.8f}")
    print(f"  结果一致: {out_diff < 1e-5 and h_diff < 1e-5 and c_diff < 1e-5}")


if __name__ == "__main__":
    demo_lstm()