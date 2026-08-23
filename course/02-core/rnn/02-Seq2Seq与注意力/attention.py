import torch
import torch.nn as nn
import torch.nn.functional as F


class BahdanauAttention(nn.Module):
    """
    Bahdanau 加性注意力

    对齐分数: e_{ti} = v^T tanh(W s_{t-1} + U h_i)
    """

    def __init__(self, hidden_size):
        super().__init__()
        self.W = nn.Linear(hidden_size, hidden_size, bias=False)
        self.U = nn.Linear(hidden_size, hidden_size, bias=False)
        self.v = nn.Linear(hidden_size, 1, bias=False)

    def forward(self, s_prev, enc_outputs):
        """
        参数:
            s_prev: (batch, hidden_size) 解码器前一隐藏状态
            enc_outputs: (batch, seq_len, hidden_size) 编码器所有输出

        返回:
            context: (batch, hidden_size)
            attention_weights: (batch, seq_len)
        """
        score = self.v(torch.tanh(
            self.W(s_prev).unsqueeze(1) + self.U(enc_outputs)
        )).squeeze(-1)

        attention_weights = F.softmax(score, dim=1)

        context = torch.bmm(attention_weights.unsqueeze(1), enc_outputs).squeeze(1)

        return context, attention_weights


class LuongAttention(nn.Module):
    """
    Luong 通用注意力

    对齐分数: score(s_t, h_i) = s_t^T W h_i
    """

    def __init__(self, hidden_size):
        super().__init__()
        self.W = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, s_t, enc_outputs):
        """
        参数:
            s_t: (batch, hidden_size) 解码器当前隐藏状态
            enc_outputs: (batch, seq_len, hidden_size)

        返回:
            context: (batch, hidden_size)
            attention_weights: (batch, seq_len)
        """
        # 通用打分: s_t^T W h_i
        score = torch.bmm(s_t.unsqueeze(1), self.W(enc_outputs).transpose(1, 2)).squeeze(1)

        attention_weights = F.softmax(score, dim=1)

        context = torch.bmm(attention_weights.unsqueeze(1), enc_outputs).squeeze(1)

        return context, attention_weights


class DotAttention(nn.Module):
    """
    点积注意力

    score(s_t, h_i) = s_t^T h_i / sqrt(d)
    """

    def __init__(self):
        super().__init__()

    def forward(self, s_t, enc_outputs):
        d_k = s_t.shape[-1]
        score = torch.bmm(s_t.unsqueeze(1), enc_outputs.transpose(1, 2)).squeeze(1) / (d_k ** 0.5)
        attention_weights = F.softmax(score, dim=1)
        context = torch.bmm(attention_weights.unsqueeze(1), enc_outputs).squeeze(1)
        return context, attention_weights


def demo_attention():
    """演示各种注意力机制"""
    print("=" * 60)
    print("注意力机制演示")
    print("=" * 60)

    batch_size, hidden_size, seq_len = 2, 32, 6

    s_prev = torch.randn(batch_size, hidden_size)
    enc_outputs = torch.randn(batch_size, seq_len, hidden_size)

    attentions = {
        "Bahdanau": BahdanauAttention(hidden_size),
        "Luong": LuongAttention(hidden_size),
        "Dot": DotAttention(),
    }

    for name, attn in attentions.items():
        context, weights = attn(s_prev, enc_outputs)
        print(f"\n{name} 注意力:")
        print(f"  context shape: {context.shape}")
        print(f"  weights shape: {weights.shape}")
        print(f"  weights 和: {weights.sum(dim=1)}")

    # 可视化注意力权重
    print("\nBahdanau 注意力权重（第一个样本）:")
    _, weights = BahdanauAttention(hidden_size)(s_prev, enc_outputs)
    for i in range(seq_len):
        bar = "#" * int(weights[0, i].item() * 40)
        print(f"  位置{i}: {weights[0, i].item():.4f} {bar}")


if __name__ == "__main__":
    demo_attention()