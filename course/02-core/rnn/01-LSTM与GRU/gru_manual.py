import torch
import torch.nn as nn


class ManualGRUCell(nn.Module):
    """
    手动实现的 GRU Cell

    一步 GRU 计算，包含更新门和重置门
    """

    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size

        self.W_ih = nn.Parameter(torch.randn(3 * hidden_size, input_size) * 0.01)
        self.W_hh = nn.Parameter(torch.randn(3 * hidden_size, hidden_size) * 0.01)
        self.b_ih = nn.Parameter(torch.zeros(3 * hidden_size))
        self.b_hh = nn.Parameter(torch.zeros(3 * hidden_size))

    def forward(self, x, h_prev):
        """
        参数:
            x: (batch, input_size)
            h_prev: (batch, hidden_size)

        返回:
            h_next: (batch, hidden_size)
        """
        x_part = x @ self.W_ih.T + self.b_ih
        h_part = h_prev @ self.W_hh.T + self.b_hh

        x_z, x_r, x_n = x_part.chunk(3, dim=1)
        h_z, h_r, h_n = h_part.chunk(3, dim=1)

        z_gate = torch.sigmoid(x_z + h_z)
        r_gate = torch.sigmoid(x_r + h_r)

        h_tilde = torch.tanh(x_n + r_gate * h_n)

        h_next = (1 - z_gate) * h_prev + z_gate * h_tilde

        return h_next


class ManualGRU(nn.Module):
    """
    手动实现的完整 GRU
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
            self.cells.append(ManualGRUCell(layer_input, hidden_size))

    def forward(self, x, h_0=None):
        if self.batch_first:
            x = x.transpose(0, 1)

        seq_len, batch_size, _ = x.shape

        if h_0 is None:
            h = [torch.zeros(batch_size, self.hidden_size) for _ in range(self.num_layers)]
        else:
            h = [h_0[i] for i in range(self.num_layers)]

        outputs = []

        for t in range(seq_len):
            x_t = x[t]
            for layer in range(self.num_layers):
                h[layer] = self.cells[layer](x_t, h[layer])
                x_t = h[layer]
            outputs.append(h[-1])

        outputs = torch.stack(outputs, dim=0)

        if self.batch_first:
            outputs = outputs.transpose(0, 1)

        h_n = torch.stack(h, dim=0)

        return outputs, h_n


def demo_gru():
    """演示手动 GRU 与 nn.GRU 的对比"""
    print("=" * 60)
    print("手动 GRU 实现演示")
    print("=" * 60)

    input_size, hidden_size = 10, 20
    batch_size, seq_len = 4, 8

    gru_pt = nn.GRU(input_size, hidden_size, batch_first=True)
    gru_manual = ManualGRU(input_size, hidden_size, batch_first=True)

    with torch.no_grad():
        gru_manual.cells[0].W_ih.data.copy_(gru_pt.weight_ih_l0.data)
        gru_manual.cells[0].W_hh.data.copy_(gru_pt.weight_hh_l0.data)
        gru_manual.cells[0].b_ih.data.copy_(gru_pt.bias_ih_l0.data)
        gru_manual.cells[0].b_hh.data.copy_(gru_pt.bias_hh_l0.data)

    x = torch.randn(batch_size, seq_len, input_size)

    out_pt, h_pt = gru_pt(x)
    out_manual, h_manual = gru_manual(x)

    out_diff = (out_pt - out_manual).abs().max().item()
    h_diff = (h_pt - h_manual).abs().max().item()

    print(f"\n  输出差异: {out_diff:.8f}")
    print(f"  h_n 差异: {h_diff:.8f}")
    print(f"  结果一致: {out_diff < 1e-5 and h_diff < 1e-5}")


if __name__ == "__main__":
    demo_gru()