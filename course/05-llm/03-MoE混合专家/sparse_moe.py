import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import List, Tuple


class SparseMoE(nn.Module):
    def __init__(self, d_model: int, d_ff: int, num_experts: int, top_k: int = 2,
                 capacity_factor: float = 1.5):
        super().__init__()
        self.top_k = top_k
        self.num_experts = num_experts
        self.capacity_factor = capacity_factor
        self.gate = nn.Linear(d_model, num_experts, bias=False)
        self.experts = nn.ModuleList([
            nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model))
            for _ in range(num_experts)
        ])

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, S, D = x.shape
        x_flat = x.reshape(-1, D)
        logits = self.gate(x_flat)
        topk_vals, topk_idx = torch.topk(logits, self.top_k, dim=-1)
        weights = F.softmax(topk_vals, dim=-1)

        capacity = int(self.capacity_factor * B * S * self.top_k / self.num_experts)
        output = torch.zeros_like(x_flat)
        load = torch.zeros(self.num_experts)

        for k in range(self.top_k):
            idx = topk_idx[:, k]
            w = weights[:, k].unsqueeze(-1)
            for e in range(self.num_experts):
                mask = (idx == e)
                load[e] += mask.float().sum()
                if mask.any():
                    token_indices = torch.where(mask)[0]
                    if capacity > 0 and len(token_indices) > capacity:
                        token_indices = token_indices[:capacity]
                    expert_out = self.experts[e](x_flat[token_indices])
                    output[token_indices] += expert_out * w[token_indices]

        load = load / (load.sum() + 1e-6)
        return output.view(B, S, D), load


def run_sparse_moe_demo():
    print("=" * 60)
    print("稀疏 MoE 层演示")
    print("=" * 60)

    torch.manual_seed(42)
    moe = SparseMoE(64, 128, 8, top_k=2)
    x = torch.randn(2, 8, 64)
    out, load = moe(x)

    print(f"输出形状: {out.shape}")
    print(f"专家负载分布: {load.tolist()}")
    max_load = load.max().item()
    min_load = load.min().item()
    print(f"负载不均衡度: {max_load - min_load:.4f}")

    if max_load > 0:
        print(f"均衡率 (min/max): {min_load/max_load:.2f}")
    print("\n容量因子限制 + 负载均衡")


if __name__ == "__main__":
    run_sparse_moe_demo()