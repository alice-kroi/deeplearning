import torch
import torch.nn as nn
import torch.nn.functional as F
from encoder import Encoder
from decoder import Decoder
from attention import BahdanauAttention


class Seq2SeqWithAttention(nn.Module):
    """
    带 Bahdanau 注意力的 Seq2Seq 模型

    结构: Encoder → BahdanauAttention → Decoder
    """

    def __init__(self, input_size, output_size, hidden_size, num_layers=1):
        super().__init__()
        self.output_size = output_size
        self.hidden_size = hidden_size

        self.encoder = Encoder(input_size, hidden_size, num_layers)
        self.attention = BahdanauAttention(hidden_size)
        self.decoder_embedding = nn.Linear(output_size, hidden_size)
        self.decoder_lstm = nn.LSTM(
            hidden_size + hidden_size, hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )
        self.output_proj = nn.Linear(hidden_size + hidden_size, output_size)

    def forward(self, x, y_target=None, teacher_forcing_ratio=0.5):
        """
        参数:
            x: (batch, src_len, input_size) 输入序列
            y_target: (batch, tgt_len) 目标序列（用于 teacher forcing）
            teacher_forcing_ratio: teacher forcing 比例

        返回:
            outputs: (batch, tgt_len, output_size)
            attention_weights: (batch, tgt_len, src_len)
        """
        enc_outputs, (h_enc, c_enc) = self.encoder(x)

        batch_size = x.shape[0]
        tgt_len = y_target.shape[1] - 1 if y_target is not None else 10

        # 初始化解码器状态
        s_t = h_enc[-1]
        c_t = c_enc[-1]

        # 起始 token
        y_0 = torch.zeros(batch_size, self.output_size, device=x.device)
        y_0[:, 0] = 1.0  # <sos> token

        outputs = []
        all_attention = []
        y_prev = y_0

        for t in range(tgt_len):
            # 计算注意力
            context, attn_weight = self.attention(s_t, enc_outputs)

            # 解码
            y_embed = self.decoder_embedding(y_prev.unsqueeze(1))
            lstm_input = torch.cat([y_embed, context.unsqueeze(1)], dim=-1)
            lstm_out, (s_t, c_t) = self.decoder_lstm(lstm_input, (s_t.unsqueeze(0), c_t.unsqueeze(0)))
            s_t = s_t.squeeze(0)
            c_t = c_t.squeeze(0)

            # 输出投影
            output_input = torch.cat([s_t, context], dim=-1)
            logits = self.output_proj(output_input)
            outputs.append(logits)
            all_attention.append(attn_weight)

            # Teacher forcing
            if y_target is not None and torch.rand(1).item() < teacher_forcing_ratio:
                y_prev = F.one_hot(y_target[:, t + 1].long(), self.output_size).float()
            else:
                y_prev = F.one_hot(logits.argmax(dim=-1), self.output_size).float()

        outputs = torch.stack(outputs, dim=1)
        all_attention = torch.stack(all_attention, dim=1)

        return outputs, all_attention


class SimpleSeq2Seq(nn.Module):
    """
    简化版 Seq2Seq（无注意力）

    编码器输出最后状态作为解码器初始状态
    """

    def __init__(self, input_size, output_size, hidden_size):
        super().__init__()
        self.output_size = output_size
        self.encoder = Encoder(input_size, hidden_size)
        self.decoder = Decoder(output_size, hidden_size)

    def forward(self, x, y_target=None, target_len=10):
        enc_outputs, (h_n, c_n) = self.encoder(x)

        batch_size = x.shape[0]
        state = (h_n, c_n)

        y_0 = torch.zeros(batch_size, self.output_size, device=x.device)
        y_0[:, 0] = 1.0

        outputs = []
        y_prev = torch.zeros(batch_size, dtype=torch.long, device=x.device)

        for t in range(target_len):
            logits, state = self.decoder(y_prev, state)
            outputs.append(logits)
            y_prev = logits.argmax(dim=-1)

        return torch.stack(outputs, dim=1)


def train_seq2seq():
    """训练 Seq2Seq 模型完成简单序列转换任务"""
    print("=" * 60)
    print("Seq2Seq 带注意力模型演示")
    print("=" * 60)

    torch.manual_seed(42)

    input_size = 10
    output_size = 10
    hidden_size = 32

    model = Seq2SeqWithAttention(input_size, output_size, hidden_size)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    criterion = nn.CrossEntropyLoss()

    # 合成任务: 反转序列
    # 输入: [0,1,2,3,4,5,6,7,8,9] 的 embedding
    # 目标: 反向的序列
    src_len = 5
    tgt_len = 5

    # 生成合成数据
    X = torch.zeros(50, src_len, input_size)
    for i in range(50):
        for j in range(src_len):
            X[i, j, (i + j) % input_size] = 1.0

    y = torch.zeros(50, tgt_len, dtype=torch.long)
    for i in range(50):
        for j in range(tgt_len):
            y[i, j] = (i + (tgt_len - 1 - j)) % output_size

    print(f"\n输入形状: {X.shape}")
    print(f"目标形状: {y.shape}")

    print(f"\n开始训练 (30 epochs)...")
    tgt_len = y.shape[1] - 1
    for epoch in range(30):
        optimizer.zero_grad()
        outputs, attn_weights = model(X, y, teacher_forcing_ratio=0.8)

        loss = 0.0
        for t in range(tgt_len):
            loss += criterion(outputs[:, t, :], y[:, t + 1])
        loss = loss / tgt_len

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        if (epoch + 1) % 10 == 0:
            with torch.no_grad():
                preds = outputs.argmax(dim=-1)
                targets = y[:, 1:tgt_len + 1]
                correct = (preds == targets).float().mean().item()
            print(f"  Epoch {epoch+1}: loss={loss.item():.4f}, acc={correct:.4f}")

    # 展示注意力权重
    print(f"\n注意力权重可视化（第一个样本）:")
    with torch.no_grad():
        _, attn = model(X[:1], teacher_forcing_ratio=0.0)
        attn_sample = attn[0]
        print(f"  注意力矩阵形状: {attn_sample.shape}")
        print(f"  每步注意力分布:")
        for t in range(min(3, attn_sample.shape[0])):
            weights = attn_sample[t]
            bar = "".join(["█" if w > 0.2 else "·" for w in weights])
            print(f"    步{t}: [{bar}] sum={weights.sum():.4f}")


if __name__ == "__main__":
    train_seq2seq()