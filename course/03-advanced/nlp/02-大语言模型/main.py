import torch
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from small_gpt import SmallGPT
from training import train_language_model as train_lm
from sampling import greedy_decode, temperature_sample, top_k_sample


def demo_model():
    print("=" * 60)
    print("【1】Small GPT 模型")
    print("=" * 60)
    vocab_size = 32
    d_model, num_heads, d_ff, num_layers = 16, 4, 64, 2
    max_len = 16
    model = SmallGPT(vocab_size, d_model, num_heads, d_ff, num_layers, max_len)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  参数量: {total_params:,}")
    tokens = torch.randint(1, vocab_size, (2, 8))
    logits = model(tokens)
    print(f"  输入: {list(tokens.shape)}, 输出: {list(logits.shape)}")


def main():
    print("=" * 60)
    print("  大语言模型 — 完整演示")
    print("=" * 60)
    demo_model()

    print("\n" + "=" * 60)
    print("【2】语言模型训练")
    print("=" * 60)
    train_lm()

    print("\n" + "=" * 60)
    print("【3】文本生成演示")
    print("=" * 60)
    from training import generate_training_data
    data, vocab, itoc = generate_training_data()
    vocab_size = len(vocab)
    d_model, num_heads, d_ff, num_layers = 16, 4, 64, 2
    model = SmallGPT(vocab_size, d_model, num_heads, d_ff, num_layers, 16)
    model.eval()

    prompt = torch.tensor([[1, 3]], dtype=torch.long)
    with torch.no_grad():
        result = greedy_decode(model, prompt, max_new_tokens=8)
        print(f"  贪心生成: {[itoc.get(x, '?') for x in result[0].tolist()]}")

    print("\n" + "=" * 60)
    print("  所有演示完成！")
    print("=" * 60)


if __name__ == "__main__":
    main()