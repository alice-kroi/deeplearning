import torch
import torch.nn as nn


class Encoder(nn.Module):
    """
    RNN 编码器

    读取输入序列，输出所有时间步的隐藏状态
    """

    def __init__(self, input_size, hidden_size, num_layers=1, bidirectional=False):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bidirectional = bidirectional

        self.embedding = nn.Linear(input_size, hidden_size)
        self.lstm = nn.LSTM(
            hidden_size, hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=bidirectional,
        )

    def forward(self, x, lengths=None):
        """
        参数:
            x: (batch, seq_len, input_size)
            lengths: (batch,) 序列长度

        返回:
            outputs: (batch, seq_len, hidden_size)
            (h_n, c_n): 最后时刻状态
        """
        x_embed = self.embedding(x)

        if lengths is not None:
            packed = nn.utils.rnn.pack_padded_sequence(
                x_embed, lengths.cpu(), batch_first=True, enforce_sorted=False
            )
            outputs, (h_n, c_n) = self.lstm(packed)
            outputs, _ = nn.utils.rnn.pad_packed_sequence(outputs, batch_first=True)
        else:
            outputs, (h_n, c_n) = self.lstm(x_embed)

        return outputs, (h_n, c_n)


class GRUEncoder(nn.Module):
    """GRU 编码器"""

    def __init__(self, input_size, hidden_size, num_layers=1):
        super().__init__()
        self.embedding = nn.Linear(input_size, hidden_size)
        self.gru = nn.GRU(hidden_size, hidden_size, num_layers=num_layers, batch_first=True)

    def forward(self, x):
        x_embed = self.embedding(x)
        outputs, h_n = self.gru(x_embed)
        return outputs, h_n


def demo_encoder():
    """演示编码器"""
    print("=" * 60)
    print("Seq2Seq 编码器演示")
    print("=" * 60)

    input_size, hidden_size = 10, 32
    batch_size, seq_len = 4, 8

    encoder = Encoder(input_size, hidden_size, num_layers=1)
    x = torch.randn(batch_size, seq_len, input_size)

    outputs, (h_n, c_n) = encoder(x)

    print(f"\n输入: {x.shape}")
    print(f"编码器输出: {outputs.shape}")
    print(f"h_n: {h_n.shape}")
    print(f"c_n: {c_n.shape}")

    # 双向编码器
    encoder_bi = Encoder(input_size, hidden_size, num_layers=1, bidirectional=True)
    outputs_bi, (h_n_bi, c_n_bi) = encoder_bi(x)
    print(f"\n双向编码器输出: {outputs_bi.shape}")
    print(f"h_n (bidirectional): {h_n_bi.shape}")


if __name__ == "__main__":
    demo_encoder()