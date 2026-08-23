import torch
import torch.nn as nn


def compare_peft_methods():
    print("=" * 60)
    print("PEFT 方法对比")
    print("=" * 60)

    methods = [
        ("全量微调", 100.0, "高精度，资源消耗大"),
        ("LoRA (r=4)", 0.5, "低秩分解，高效"),
        ("QLoRA", 0.125, "NF4 量化 + LoRA"),
        ("Adapter", 1.0, "瓶颈层，多任务友好"),
        ("Prefix Tuning", 0.5, "前缀优化，适合生成"),
        ("P-Tuning", 0.5, "软提示优化"),
    ]

    print(f"{'方法':<16} {'参数占比':>10} {'特点':<30}")
    print("-" * 60)
    for name, ratio, desc in methods:
        print(f"{name:<16} {ratio:>8.2f}% {desc:<30}")

    print("\n选择建议:")
    print("  - 通用场景: LoRA (平衡精度与效率)")
    print("  - 资源受限: QLoRA (显存节省 4x)")
    print("  - 多任务: Adapter (共享+专属)")


if __name__ == "__main__":
    compare_peft_methods()
