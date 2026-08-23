import torch
import torch.nn as nn


class Decoder(nn.Module):
    """
    RNN 解码器（无注意力）

    使用编码器最后状态初始化，逐步生成输出
    """

    def __init__(self, output_size, hidden_size, num_layers=1):
        super().__init__()
        self.output_size = output_size
        self.hidden_size = hidden_size

        self.embedding = nn.Embedding(output_size, hidden_size)
        self.lstm = nn.LSTM(
            hidden_size, hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )
        self.output_proj = nn.Linear(hidden_size, output_size)

    def forward(self, y_prev, state):
        """
        参数:
            y_prev: (batch,) 前一步的 token (整数索引)
            state: (h, c) 解码器状态

        返回:
            logits: (batch, output_size)
            (h, c): 新状态
        """
        y_embed = self.embedding(y_prev)
        output, (h, c) = self.lstm(y_embed.unsqueeze(1), state)
        logits = self.output_proj(output.squeeze(1))
        return logits, (h, c)


class GRUDecoder(nn.Module):
    """GRU 解码器"""

    def __init__(self, output_size, hidden_size):
        super().__init__()
        self.embedding = nn.Embedding(output_size, hidden_size)
        self.gru = nn.GRU(hidden_size, hidden_size, batch_first=True)
        self.output_proj = nn.Linear(hidden_size, output_size)

    def forward(self, y_prev, h_prev):
        y_embed = self.embedding(y_prev)
        output, h_new = self.gru(y_embed.unsqueeze(1), h_prev)
        logits = self.output_proj(output.squeeze(1))
        return logits, h_new


def demo_decoder():
    """演示解码器"""
    print("=" * 60)
    print("Seq2Seq 解码器演示")
    print("=" * 60)

    output_size, hidden_size = 10, 32
    batch_size = 4

    decoder = Decoder(output_size, hidden_size)

    y_prev = torch.randint(0, output_size, (batch_size,))
    state = (torch.randn(1, batch_size, hidden_size),
             torch.randn(1, batch_size, hidden_size))

    logits, new_state = decoder(y_prev, state)

    print(f"\n前一步 token: {y_prev.shape}")
    print(f"解码 logits: {logits.shape}")
    print(f"新 h: {new_state[0].shape}")
    print(f"新 c: {new_state[1].shape}")


if __name__ == "__main__":
    demo_decoder()