import torch
import torch.nn as nn


def estimate_transformer_flops(d_model: int, d_ff: int, num_layers: int,
                                 seq_len: int, vocab_size: int) -> float:
    attention_flops = 2 * d_model * d_model * seq_len * seq_len
    ffn_flops = 2 * d_model * d_ff * seq_len
    total_per_layer = attention_flops * 2 + ffn_flops * 2
    embedding_flops = d_model * vocab_size
    output_flops = d_model * vocab_size * seq_len
    return (total_per_layer * num_layers + embedding_flops + output_flops) * 2


def estimate_moe_flops(d_model: int, d_ff: int, num_layers: int,
                        num_experts: int, top_k: int, seq_len: int,
                        vocab_size: int) -> float:
    dense_flops = estimate_transformer_flops(d_model, d_ff, num_layers, seq_len, vocab_size)
    expert_ratio = top_k / num_experts
    return dense_flops * (1 + expert_ratio * (num_experts - 1))


def run_flops_comparison():
    print("=" * 60)
    print("FLOPs 对比: 稠密 vs MoE")
    print("=" * 60)

    configs = [
        ("小模型", 512, 2048, 6, 128, 30522),
        ("中模型", 1024, 4096, 12, 256, 30522),
        ("大模型", 2048, 8192, 24, 512, 30522),
    ]

    print(f"{'模型':<10} {'稠密 GFLOPs':>12} {'MoE GFLOPs':>12} {'加速比':>8} {'参数放大':>10}")
    print("-" * 60)

    for name, d, dff, layers, seq, vocab in configs:
        dense = estimate_transformer_flops(d, dff, layers, seq, vocab)
        moe = estimate_moe_flops(d, dff, layers, 8, 2, seq, vocab)
        speedup = dense / moe
        param_increase = 1 + 8
        print(f"{name:<10} {dense/1e9:>12.1f} {moe/1e9:>12.1f} {speedup:>8.2f}x {param_increase:>8}x")

    print("\nMoE FLOPs 分析:")
    print("  1. 总 FLOPs 增加（更多参数），但每 token 计算量相近")
    print("  2. 稀疏激活: 有效参数大幅增加而 FLOPs 增幅较小")
    print("  3. 实际加速取决于硬件实现和专家并行度")


if __name__ == "__main__":
    run_flops_comparison()