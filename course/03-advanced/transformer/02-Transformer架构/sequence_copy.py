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
from transformer import MiniTransformer


def generate_copy_data(vocab_size, seq_len, num_samples):
    data = []
    for _ in range(num_samples):
        seq = torch.randint(1, vocab_size, (seq_len,))
        data.append(seq)
    return data


def train_sequence_copy():
    print("=== 序列复制任务训练 ===")
    vocab_size = 32
    d_model = 16
    num_heads = 4
    d_ff = 64
    num_layers = 2
    max_len = 16
    seq_len = 6
    num_samples = 200
    epochs = 30
    lr = 0.001

    model = MiniTransformer(vocab_size, d_model, num_heads, d_ff, num_layers, max_len)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"模型参数量: {total_params:,}")

    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    data = generate_copy_data(vocab_size, seq_len, num_samples)
    losses = []

    for epoch in range(epochs):
        total_loss = 0.0
        model.train()
        for seq in data:
            x = seq.unsqueeze(0)
            logits = model(x)
            loss = criterion(logits.squeeze(0), seq)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        avg_loss = total_loss / len(data)
        losses.append(avg_loss)
        if (epoch + 1) % 10 == 0:
            print(f"  Epoch {epoch + 1}/{epochs}, Loss: {avg_loss:.4f}")

    print(f"\n  最终 Loss: {losses[-1]:.4f}")

    model.eval()
    with torch.no_grad():
        test_seq = torch.randint(1, vocab_size, (1, seq_len))
        logits = model(test_seq)
        pred = logits.argmax(dim=-1)
        print(f"  输入: {test_seq[0].tolist()}")
        print(f"  预测: {pred[0].tolist()}")
        accuracy = (pred == test_seq).float().mean().item()
        print(f"  复制准确率: {accuracy:.2%}")

    if HAS_MPL:
        plt.figure(figsize=(8, 4))
        plt.plot(losses, 'b-', label='Training Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('序列复制任务训练曲线')
        plt.legend()
        plt.grid(True)
        plt.savefig('sequence_copy_loss.png', dpi=100, bbox_inches='tight')
        print("\n  训练曲线已保存: sequence_copy_loss.png")
        plt.close()


if __name__ == "__main__":
    train_sequence_copy()