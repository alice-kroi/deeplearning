import torch
import torch.nn as nn


class AdapterLayer(nn.Module):
    def __init__(self, d_model: int, bottleneck_dim: int = 32, dropout: float = 0.1):
        super().__init__()
        self.down_proj = nn.Linear(d_model, bottleneck_dim)
        self.activation = nn.GELU()
        self.up_proj = nn.Linear(bottleneck_dim, d_model)
        self.dropout = nn.Dropout(dropout)
        self.scale = nn.Parameter(torch.ones(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.scale * self.dropout(self.up_proj(self.activation(self.down_proj(x))))


def add_adapters_to_model(model: nn.Module, bottleneck_dim: int = 32):
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear) and module.out_features == module.in_features:
            adapter = AdapterLayer(module.in_features, bottleneck_dim)
            parent_name = ".".join(name.split(".")[:-1])
            attr_name = name.split(".")[-1]
            parent = model
            for part in parent_name.split("."):
                if part:
                    parent = getattr(parent, part)
            setattr(parent, attr_name, nn.Sequential(module, adapter))


def run_adapter_demo():
    print("=" * 60)
    print("Adapter 瓶颈层演示")
    print("=" * 60)

    torch.manual_seed(42)
    adapter = AdapterLayer(64, bottleneck_dim=16)
    x = torch.randn(4, 8, 64)
    out = adapter(x)
    print(f"Adapter 输入: {x.shape}")
    print(f"Adapter 输出: {out.shape}")

    total = sum(p.numel() for p in adapter.parameters())
    print(f"Adapter 参数量: {total:,}")
    print(f"原始线性层参数量: {64*64:,}")
    print(f"增加比例: {total / (64*64) * 100:.1f}%")

    print("\nAdapter: 瓶颈结构，参数量少，适合多任务学习")


if __name__ == "__main__":
    run_adapter_demo()