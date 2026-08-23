import torch
import torch.nn as nn
import torch.nn.functional as F


class DeepSeekMoELayer(nn.Module):
    def __init__(self, d_model: int, d_ff: int, num_experts: int = 64,
                 top_k: int = 8, d_shared: int = 128):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.gate = nn.Linear(d_model, num_experts, bias=False)
        self.shared_expert = nn.Sequential(
            nn.Linear(d_model, d_shared), nn.GELU(), nn.Linear(d_shared, d_model)
        )
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d_model, d_ff // 2), nn.GELU(), nn.Linear(d_ff // 2, d_model)
            ) for _ in range(num_experts)
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, seq, d = x.shape
        x_flat = x.view(-1, d)
        shared_out = self.shared_expert(x_flat)

        logits = self.gate(x_flat)
        topk_logits, topk_idx = torch.topk(logits, self.top_k, dim=-1)
        weights = F.softmax(topk_logits, dim=-1)

        expert_out = torch.zeros_like(x_flat)
        for k in range(self.top_k):
            idx = topk_idx[:, k]
            w = weights[:, k].unsqueeze(-1)
            for e in range(self.num_experts):
                mask = (idx == e)
                if mask.any():
                    expert_out[mask] += self.experts[e](x_flat[mask]) * w[mask]

        return (shared_out + expert_out).view(batch, seq, d)


def run_deepseek_moe_demo():
    print("=" * 60)
    print("DeepSeek 风格 MoE 演示")
    print("=" * 60)

    torch.manual_seed(42)
    d_model = 128
    num_experts = 16
    top_k = 4

    layer = DeepSeekMoELayer(d_model, 256, num_experts, top_k, 64)
    x = torch.randn(2, 8, d_model)
    out = layer(x)

    total = sum(p.numel() for p in layer.parameters())
    active = d_model * 64 + top_k * (d_model * 128)
    print(f"总参数量: {total:,}")
    print(f"每token激活参数: {active:,} (共享+top_k专家)")
    print(f"输出形状: {out.shape}")

    print("\nDeepSeek MoE 特点：")
    print("  1. 共享专家: 所有 token 都经过，保证基础能力")
    print("  2. 路由专家: top_k 动态选择，扩大容量")
    print("  3. 细粒度路由: 专家内部维度更小")


if __name__ == "__main__":
    run_deepseek_moe_demo()