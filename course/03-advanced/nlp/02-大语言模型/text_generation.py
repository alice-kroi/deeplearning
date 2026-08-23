import torch
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from small_gpt import SmallGPT
from sampling import greedy_decode, temperature_sample, top_k_sample, top_p_sample


def demo_sampling():
    print("=" * 60)
    print("【1】解码策略演示")
    print("=" * 60)
    vocab_size = 32
    d_model, num_heads, d_ff, num_layers = 16, 4, 64, 2
    max_len = 16
    model = SmallGPT(vocab_size, d_model, num_heads, d_ff, num_layers, max_len)
    model.eval()

    prompt = torch.tensor([[1, 4]], dtype=torch.long)
    print(f"  初始 prompt: {prompt[0].tolist()}")

    with torch.no_grad():
        result_greedy = greedy_decode(model, prompt.clone(), max_new_tokens=6)
        print(f"  贪心生成: {result_greedy[0].tolist()}")

        logits = model(prompt)[:, -1, :]
        result_temp = prompt.clone()
        for _ in range(6):
            logits = model(result_temp)[:, -1, :]
            next_tok = temperature_sample(logits, temperature=0.8)
            result_temp = torch.cat([result_temp, next_tok], dim=1)
        print(f"  温度采样(T=0.8): {result_temp[0].tolist()}")

        result_topk = prompt.clone()
        for _ in range(6):
            logits = model(result_topk)[:, -1, :]
            next_tok = top_k_sample(logits, k=5)
            result_topk = torch.cat([result_topk, next_tok], dim=1)
        print(f"  Top-k采样(k=5): {result_topk[0].tolist()}")


def main():
    print("=" * 60)
    print("  大语言模型 — 完整演示")
    print("=" * 60)
    demo_sampling()

    print("\n" + "=" * 60)
    print("【2】语言模型训练")
    print("=" * 60)
    from training import train_lm
    train_lm()

    print("\n" + "=" * 60)
    print("  所有演示完成！")
    print("=" * 60)


if __name__ == "__main__":
    main()