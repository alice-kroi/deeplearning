import torch
import torch.nn as nn
import math


class LoRALayer(nn.Module):
    def __init__(self, in_features: int, out_features: int, rank: int = 4, alpha: float = 8.0):
        super().__init__()
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank
        self.linear = nn.Linear(in_features, out_features, bias=False)
        self.lora_A = nn.Parameter(torch.randn(in_features, rank) * 0.02)
        self.lora_B = nn.Parameter(torch.zeros(rank, out_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x) + (x @ self.lora_A @ self.lora_B) * self.scaling


def apply_lora_to_model(model: nn.Module, rank: int = 4, alpha: float = 8.0):
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            lora = LoRALayer(module.in_features, module.out_features, rank, alpha)
            lora.linear.weight.data.copy_(module.weight.data)
            if module.bias is not None:
                lora.linear.bias = nn.Parameter(module.bias.data.clone())
            parent_name = ".".join(name.split(".")[:-1])
            attr_name = name.split(".")[-1]
            parent = model
            for part in parent_name.split("."):
                if part:
                    parent = getattr(parent, part)
            setattr(parent, attr_name, lora)


def run_lora_demo():
    print("=" * 60)
    print("LoRA 微调演示")
    print("=" * 60)

    torch.manual_seed(42)
    model = nn.Sequential(
        nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 32), nn.ReLU(), nn.Linear(32, 10)
    )

    total_before = sum(p.numel() for p in model.parameters())
    apply_lora_to_model(model, rank=4, alpha=8)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    for name, p in model.named_parameters():
        if "lora_" in name:
            p.requires_grad = True
        else:
            p.requires_grad = False
    trainable_lora = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"原始参数量: {total_before:,}")
    print(f"LoRA 可训练参数: {trainable_lora:,}")
    print(f"压缩比: {total_before / trainable_lora:.1f}x")
    print(f"可训练参数占比: {trainable_lora / total_before * 100:.2f}%")

    x = torch.randn(4, 64)
    out = model(x)
    print(f"LoRA 前向输出: shape={out.shape}")

    print("\nLoRA: 低秩分解，只训练 A 和 B 矩阵，高效微调")


if __name__ == "__main__":
    run_lora_demo()