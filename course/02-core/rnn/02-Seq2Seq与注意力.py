"""
02-Seq2Seq与注意力.py
=====================
本脚本演示：
1. Encoder-Decoder 基础架构
2. Bahdanau 注意力的实现
3. 在合成"反转数字序列"任务上训练 Seq2Seq + 注意力
4. 提取并打印注意力权重矩阵
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim


# ============================================================
# 一、合成任务：反转数字序列
# ============================================================
# 词表：<pad>=0, <sos>=1, <eos>=2, 数字 3-12（共 10 个数字）
PAD, SOS, EOS = 0, 1, 2
VOCAB_SIZE = 13   # 0,1,2 + 10 个数字
MAX_LEN = 6       # 序列最大长度（不含 sos/eos）


def make_reverse_data(n=200, max_len=MAX_LEN, seed=0):
    """生成"反转数字序列"任务：输入 [3,5,7] -> 输出 [7,5,3]"""
    torch.manual_seed(seed)
    inputs, outputs = [], []
    for _ in range(n):
        L = torch.randint(2, max_len + 1, (1,)).item()
        seq = torch.randint(3, VOCAB_SIZE, (L,)).tolist()
        inputs.append(seq)
        outputs.append(seq[::-1])  # 反转
    return inputs, outputs


def pad_batch(seqs, max_len):
    """将变长序列 padding 到 max_len"""
    out = torch.full((len(seqs), max_len), PAD, dtype=torch.long)
    for i, s in enumerate(seqs):
        out[i, :len(s)] = torch.tensor(s, dtype=torch.long)
    return out


# ============================================================
# 二、Encoder
# ============================================================
class Encoder(nn.Module):
    def __init__(self, vocab_size, emb_dim, hid_dim):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=PAD)
        self.lstm = nn.LSTM(emb_dim, hid_dim, batch_first=True)

    def forward(self, x):
        # x: (B, T_in)
        emb = self.emb(x)
        outputs, (h_n, c_n) = self.lstm(emb)  # outputs: (B, T, H)
        return outputs, (h_n, c_n)


# ============================================================
# 三、Bahdanau Attention
# ============================================================
class BahdanauAttention(nn.Module):
    def __init__(self, hid_dim):
        super().__init__()
        self.W = nn.Linear(hid_dim, hid_dim, bias=False)  # 解码器隐藏
        self.U = nn.Linear(hid_dim, hid_dim, bias=False)  # 编码器隐藏
        self.v = nn.Linear(hid_dim, 1, bias=False)

    def forward(self, s_prev, enc_outputs, mask=None):
        """
        s_prev: (B, H)
        enc_outputs: (B, T, H)
        mask: (B, T) True 表示有效位置，False 表示 padding
        返回 context: (B, H), alpha: (B, T)
        """
        # 对齐分数: v^T tanh(W s_prev + U h_i)
        score = self.v(torch.tanh(
            self.W(s_prev).unsqueeze(1) + self.U(enc_outputs)
        )).squeeze(-1)               # (B, T)
        if mask is not None:
            score = score.masked_fill(~mask, float("-inf"))
        alpha = F.softmax(score, dim=1)                  # (B, T)
        context = torch.bmm(alpha.unsqueeze(1), enc_outputs).squeeze(1)  # (B, H)
        return context, alpha


# ============================================================
# 四、Decoder（带注意力）
# ============================================================
class Decoder(nn.Module):
    def __init__(self, vocab_size, emb_dim, hid_dim):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=PAD)
        self.lstm = nn.LSTMCell(emb_dim + hid_dim, hid_dim)
        self.attn = BahdanauAttention(hid_dim)
        self.fc = nn.Linear(hid_dim + emb_dim, vocab_size)

    def forward(self, y_prev, s_prev, c_prev, enc_outputs, mask=None):
        """
        单步解码
        y_prev: (B,) 前一步 token
        s_prev, c_prev: (B, H)
        返回 logits (B, V), s_new, c_new, alpha (B, T)
        """
        context, alpha = self.attn(s_prev, enc_outputs, mask)
        emb = self.emb(y_prev)               # (B, E)
        s_new, c_new = self.lstm(
            torch.cat([emb, context], dim=1), (s_prev, c_prev)
        )
        logits = self.fc(torch.cat([s_new, emb], dim=1))
        return logits, s_new, c_new, alpha


# ============================================================
# 五、完整 Seq2Seq 模型
# ============================================================
class Seq2Seq(nn.Module):
    def __init__(self, vocab_size, emb_dim, hid_dim):
        super().__init__()
        self.encoder = Encoder(vocab_size, emb_dim, hid_dim)
        self.decoder = Decoder(vocab_size, emb_dim, hid_dim)
        self.hid_dim = hid_dim

    def forward(self, src, tgt, teacher_forcing=1.0):
        """
        训练时前向
        src: (B, T_in)
        tgt: (B, T_out) 已含 <sos> 起始
        返回 logits: (B, T_out, V)
        """
        B, T_out = tgt.shape
        enc_outputs, (h_n, c_n) = self.encoder(src)

        # mask: src 中非 pad 位置
        mask = (src != PAD)

        logits = []
        s, c = h_n[0], c_n[0]    # 用 encoder 最后一层最后时刻
        y_prev = tgt[:, 0]       # <sos>
        alphas = []
        for t in range(1, T_out):
            step_logits, s, c, alpha = self.decoder(
                y_prev, s, c, enc_outputs, mask
            )
            logits.append(step_logits)
            alphas.append(alpha)
            # teacher forcing
            if torch.rand(1).item() < teacher_forcing:
                y_prev = tgt[:, t]
            else:
                y_prev = step_logits.argmax(dim=1)
        # (T_out-1, B, V) -> (B, T_out-1, V)
        logits = torch.stack(logits, dim=1)
        alphas = torch.stack(alphas, dim=1)  # (B, T_out-1, T_in)
        return logits, alphas

    def greedy_decode(self, src, max_len=10):
        """推理：贪心解码"""
        B = src.size(0)
        enc_outputs, (h_n, c_n) = self.encoder(src)
        mask = (src != PAD)
        s, c = h_n[0], c_n[0]
        y_prev = torch.full((B,), SOS, dtype=torch.long, device=src.device)
        outputs = [y_prev]
        for _ in range(max_len):
            step_logits, s, c, _ = self.decoder(
                y_prev, s, c, enc_outputs, mask
            )
            y_prev = step_logits.argmax(dim=1)
            outputs.append(y_prev)
            if (y_prev == EOS).all():
                break
        return torch.stack(outputs, dim=1)  # (B, T)


# ============================================================
# 六、训练与评估
# ============================================================
def train_seq2seq(use_attention=True, epochs=50):
    print("=" * 60)
    print(f"训练 Seq2Seq {'（带注意力）' if use_attention else '（无注意力）'}")
    print("=" * 60)
    # 数据
    inputs, outputs = make_reverse_data(200, MAX_LEN, seed=0)
    # 输入: pad 到 MAX_LEN
    src = pad_batch(inputs, MAX_LEN)
    # 目标: <sos> + output + <eos>，pad 到 MAX_LEN+2
    tgt_full = [[SOS] + o + [EOS] for o in outputs]
    tgt = pad_batch(tgt_full, MAX_LEN + 2)

    torch.manual_seed(0)
    model = Seq2Seq(VOCAB_SIZE, emb_dim=16, hid_dim=32)
    opt = optim.Adam(model.parameters(), lr=0.01)

    for epoch in range(epochs):
        opt.zero_grad()
        logits, _ = model(src, tgt, teacher_forcing=1.0)
        # 损失：对 tgt[:, 1:] 计算交叉熵，忽略 PAD
        loss = F.cross_entropy(
            logits.reshape(-1, VOCAB_SIZE),
            tgt[:, 1:].reshape(-1),
            ignore_index=PAD,
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        if (epoch + 1) % 10 == 0:
            print(f"  epoch {epoch+1:2d} | loss={loss.item():.4f}")

    # 评估
    model.eval()
    with torch.no_grad():
        # 取前 5 个样本查看预测
        pred = model.greedy_decode(src[:5], max_len=MAX_LEN + 2)
        print("\n前 5 个样本预测:")
        for i in range(5):
            src_seq = [t for t in src[i].tolist() if t != PAD]
            tgt_seq = [t for t in tgt[i, 1:].tolist() if t not in (PAD, EOS)]
            pred_seq = []
            for t in pred[i, 1:].tolist():
                if t == EOS:
                    break
                pred_seq.append(t)
            print(f"  输入: {src_seq}")
            print(f"  目标: {tgt_seq}")
            print(f"  预测: {pred_seq}")
            print()
    return model, src, tgt


# ============================================================
# 七、注意力权重可视化（打印矩阵）
# ============================================================
def attention_visualization(model, src, tgt):
    print("=" * 60)
    print("注意力权重矩阵（第一个样本）")
    print("=" * 60)
    model.eval()
    with torch.no_grad():
        _, alphas = model(src[:1], tgt[:1], teacher_forcing=1.0)
    # alphas: (1, T_out-1, T_in)
    alpha = alphas[0]  # (T_out-1, T_in)
    src_tokens = [t for t in src[0].tolist() if t != PAD]
    tgt_tokens = [t for t in tgt[0, 1:].tolist() if t not in (PAD, EOS)]

    T_out, T_in = alpha.shape
    print("行=解码步, 列=输入位置")
    # 表头
    header = "          " + "  ".join(f"inp{i}" for i in range(T_in))
    print(header)
    for t in range(min(len(tgt_tokens), T_out)):
        row = "  ".join(f"{alpha[t, j].item():.2f}" for j in range(T_in))
        print(f"  out{t}({tgt_tokens[t]:2d})  {row}")
    print("\n说明：理想情况下，输出第 t 步应最关注输入的 (L-1-t) 位置")


if __name__ == "__main__":
    model, src, tgt = train_seq2seq(use_attention=True, epochs=50)
    attention_visualization(model, src, tgt)
    print("\n全部演示完成。")
