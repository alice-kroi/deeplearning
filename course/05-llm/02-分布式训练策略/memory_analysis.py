import torch
import torch.nn as nn


def compute_memory_analysis(
    num_params: int,
    num_layers: int,
    hidden_size: int,
    intermediate_size: int,
    seq_length: int,
    batch_size: int,
    vocab_size: int = 32000,
) -> dict:
    param_memory = num_params * 4
    grad_memory = num_params * 4
    optimizer_memory = num_params * 4 * 2
    activation_memory = batch_size * seq_length * hidden_size * 4 * num_layers * 2
    total = param_memory + grad_memory + optimizer_memory + activation_memory

    return {
        "参数 (MB)": param_memory / 1024 / 1024,
        "梯度 (MB)": grad_memory / 1024 / 1024,
        "优化器状态 (MB)": optimizer_memory / 1024 / 1024,
        "激活值 (MB)": activation_memory / 1024 / 1024,
        "总计 (GB)": total / 1024 / 1024 / 1024,
        "每参数量化": total / num_params,
    }


def run_memory_analysis():
    print("=" * 60)
    print("显存分析演示")
    print("=" * 60)

    configs = [
        ("7B", 7e9, 32, 4096, 11008, 2048, 32),
        ("13B", 13e9, 40, 5120, 13312, 2048, 32),
        ("70B", 70e9, 80, 8192, 28672, 2048, 32),
    ]

    for name, params, layers, hidden, intermediate, seq, batch in configs:
        mem = compute_memory_analysis(params, layers, hidden, intermediate, seq, batch)
        print(f"\n{name} 模型 (batch={batch}, seq={seq}):")
        for k, v in mem.items():
            if isinstance(v, float):
                print(f"  {k}: {v:.2f}")


if __name__ == "__main__":
    run_memory_analysis()