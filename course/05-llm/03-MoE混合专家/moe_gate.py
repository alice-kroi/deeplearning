import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class TopKGate(nn.Module):
    def __init__(self, d_model: int, num_experts: int, top_k: int = 2):
        super().__init__()
        self.top_k = top_k
        self.num_experts = num_experts
        self.gate_proj = nn.Linear(d_model, num_experts, bias=False)

    def forward(self, x: torch.Tensor):
        logits = self.gate_proj(x)
        top_k_logits, top_k_indices = torch.topk(logits, self.top_k, dim=-1)
        weights = F.softmax(top_k_logits, dim=-1)
        return top_k_indices, weights


class Expert(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SparseMoELayer(nn.Module):
    def __init__(self, d_model: int, d_ff: int, num_experts: int, top_k: int = 2):
        super().__init__()
        self.gate = TopKGate(d_model, num_experts, top_k)
        self.experts = nn.ModuleList([Expert(d_model, d_ff) for _ in range(num_experts)])
        self.top_k = top_k

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, d_model = x.shape
        x_flat = x.view(-1, d_model)

        indices, weights = self.gate(x_flat)

        output = torch.zeros_like(x_flat)
        for k in range(self.top_k):
            expert_idx = indices[:, k]
            weight = weights[:, k].unsqueeze(-1)
            for e_idx in range(len(self.experts)):
                mask = (expert_idx == e_idx)
                if mask.any():
                    expert_out = self.experts[e_idx](x_flat[mask])
                    output[mask] += expert_out * weight[mask]

        return output.view(batch_size, seq_len, d_model)


def run_moe_demo():
    print("=" * 60)
    print("MoE 混合专家演示")
    print("=" * 60)

    torch.manual_seed(42)
    d_model, d_ff = 64, 128
    num_experts, top_k = 4, 2

    gate = TopKGate(d_model, num_experts, top_k)
    x = torch.randn(2, 8, d_model)
    indices, weights = gate(x.view(-1, d_model))

    print(f"Top-{top_k} 门控结果:")
    print(f"  输入形状: {x.shape}")
    print(f"  专家索引 (前 8): {indices[:8].tolist()}")
    print(f"  专家权重 (前 8): {weights[:8].tolist()}")

    moe = SparseMoELayer(d_model, d_ff, num_experts, top_k)
    out = moe(x)
    print(f"\nMoE 输出形状: {out.shape}")

    total_params = sum(p.numel() for p in moe.parameters())
    dense_params = d_model * d_ff * 2 + d_model * d_model
    print(f"MoE 参数量: {total_params:,}")
    print(f"等效稠密参数 (top_k={top_k}): {total_params / num_experts * top_k:,.0f}")

    print("\nMoE 核心思想：")
    print("  1. Top-K 门控: 每个 token 选择 K 个专家")
    print("  2. 稀疏激活: 只激活部分参数，扩大模型容量")
    print("  3. 专家并行: 不同 token 走不同专家，实现条件计算")
    print("  4. 负载均衡: 防止部分专家过载")


if __name__ == "__main__":
    run_moe_demo()