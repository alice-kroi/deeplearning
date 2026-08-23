import torch
import torch.nn as nn
import torch.optim as optim
import sys
import os
try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    HAS_MPL = False

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from small_gpt import SmallGPT


def generate_training_data():
    vocab = {
        0: "[PAD]", 1: "[BOS]", 2: "[EOS]",
        3: "我", 4: "喜欢", 5: "学习", 6: "深度学习",
        7: "PyTorch", 8: "TensorFlow", 9: "是",
        10: "一个", 11: "强大", 12: "的", 13: "框架",
        14: "机器", 15: "学习", 16: "模型", 17: "可以",
        18: "用于", 19: "图像", 20: "识别", 21: "自然",
        22: "语言", 23: "处理", 24: "等", 25: "任务",
    }
    itoc = {k: v for k, v in vocab.items()}
    num_samples = 200
    seq_len = 6
    data = []
    for _ in range(num_samples):
        seq = [1]
        for _ in range(seq_len):
            seq.append(torch.randint(3, 26, (1,)).item())
        seq.append(2)
        data.append(torch.tensor(seq, dtype=torch.long))
    return data, vocab, itoc


def train_language_model():
    print("=== 小型语言模型训练演示 ===")
    data, vocab, itoc = generate_training_data()
    vocab_size = len(vocab)
    d_model = 16
    num_heads = 4
    d_ff = 64
    num_layers = 2
    max_len = 16

    model = SmallGPT(vocab_size, d_model, num_heads, d_ff, num_layers, max_len)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"词表大小: {vocab_size}")
    print(f"模型参数量: {total_params:,}")

    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()

    losses = []
    model.train()
    for epoch in range(30):
        total_loss = 0.0
        for seq in data:
            x = seq[:-1].unsqueeze(0)
            target = seq[1:]
            logits = model(x)
            loss = criterion(logits.squeeze(0), target)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        avg_loss = total_loss / len(data)
        losses.append(avg_loss)
        if (epoch + 1) % 10 == 0:
            print(f"  Epoch {epoch + 1}, Loss: {avg_loss:.4f}")

    if HAS_MPL:
        plt.figure(figsize=(8, 4))
        plt.plot(losses, 'b-')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('语言模型训练曲线')
        plt.grid(True)
        plt.savefig('lm_training_loss.png', dpi=100, bbox_inches='tight')
        print("\n  训练曲线已保存: lm_training_loss.png")
        plt.close()

    model.eval()
    with torch.no_grad():
        prompt = torch.tensor([[1, 3]], dtype=torch.long)
        for _ in range(6):
            logits = model(prompt)
            next_tok = logits[0, -1].argmax().item()
            prompt = torch.cat([prompt, torch.tensor([[next_tok]])], dim=1)
        print(f"\n  生成序列: {prompt[0].tolist()}")
        print(f"  解码: {[itoc.get(x, '?') for x in prompt[0].tolist()]}")


if __name__ == "__main__":
    train_language_model()