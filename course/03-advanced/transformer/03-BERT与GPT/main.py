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
from bert_mlm import MiniBERT, random_mask
from gpt_autoregressive import MiniGPT
from pretraining_data import generate_synthetic_sequences, create_mlm_batch, build_synthetic_vocab


def demo_bert_mlm():
    print("=" * 60)
    print("【1】BERT MLM 预训练演示")
    print("=" * 60)
    vocab_size = 32
    d_model, num_heads, d_ff, num_layers = 16, 4, 64, 2
    max_len = 16
    model = MiniBERT(vocab_size, d_model, num_heads, d_ff, num_layers, max_len)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()

    sequences, vocab_map, itoc = generate_synthetic_sequences(200, 6)
    mask_id = 3
    model.train()
    for epoch in range(20):
        total_loss = 0.0
        for i in range(0, len(sequences), 16):
            batch = sequences[i:i+16]
            masked, original, mask = create_mlm_batch(batch, mask_id, vocab_size)
            logits = model(masked)
            loss = criterion(logits[mask], original[mask])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        if (epoch + 1) % 10 == 0:
            print(f"  Epoch {epoch + 1}, Loss: {total_loss / (len(sequences) // 16):.4f}")

    model.eval()
    with torch.no_grad():
        test_seq = sequences[0].unsqueeze(0)
        masked_test, _ = random_mask(test_seq, mask_id, vocab_size)
        logits = model(masked_test)
        pred = logits.argmax(dim=-1)
        print(f"\n  原始:   {test_seq[0].tolist()}")
        print(f"  掩码后: {masked_test[0].tolist()}")
        print(f"  预测:   {pred[0].tolist()}")


def demo_gpt_autoregressive():
    print("\n" + "=" * 60)
    print("【2】GPT 自回归语言模型训练")
    print("=" * 60)
    vocab_size = 32
    d_model, num_heads, d_ff, num_layers = 16, 4, 64, 2
    max_len = 16
    model = MiniGPT(vocab_size, d_model, num_heads, d_ff, num_layers, max_len)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()

    sequences, vocab_map, itoc = generate_synthetic_sequences(200, 6)
    model.train()
    for epoch in range(20):
        total_loss = 0.0
        for seq in sequences:
            x = seq[:-1].unsqueeze(0)
            target = seq[1:]
            logits = model(x)
            loss = criterion(logits.squeeze(0), target)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        if (epoch + 1) % 10 == 0:
            print(f"  Epoch {epoch + 1}, Loss: {total_loss / len(sequences):.4f}")

    model.eval()
    with torch.no_grad():
        prompt = torch.tensor([[1, 4, 5]], dtype=torch.long)
        for _ in range(6):
            logits = model(prompt)
            next_tok = logits[0, -1].argmax().item()
            prompt = torch.cat([prompt, torch.tensor([[next_tok]])], dim=1)
        print(f"\n  生成序列: {prompt[0].tolist()}")
        print(f"  解码: {[itoc.get(x, '?') for x in prompt[0].tolist()]}")


def main():
    print("=" * 60)
    print("  BERT 与 GPT — 完整演示")
    print("=" * 60)
    demo_bert_mlm()
    demo_gpt_autoregressive()
    print("\n" + "=" * 60)
    print("  所有演示完成！")
    print("=" * 60)


if __name__ == "__main__":
    main()