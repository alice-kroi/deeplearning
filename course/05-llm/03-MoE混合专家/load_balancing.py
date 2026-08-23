import torch
import torch.nn as nn
import torch.nn.functional as F


class LoadBalancingLoss(nn.Module):
    def __init__(self, num_experts: int):
        super().__init__()
        self.num_experts = num_experts

    def forward(self, gate_logits: torch.Tensor, expert_indices: torch.Tensor) -> torch.Tensor:
        num_tokens = expert_indices.shape[0]
        expert_mask = F.one_hot(expert_indices, self.num_experts).float()
        router_prob = F.softmax(gate_logits, dim=-1)
        load = expert_mask.sum(dim=0) / num_tokens
        importance = router_prob.sum(dim=0) / num_tokens
        loss = self.num_experts * torch.sum(load * importance)
        return loss


def run_load_balancing_demo():
    print("=" * 60)
    print("负载均衡演示")
    print("=" * 60)

    torch.manual_seed(42)
    num_experts = 8
    num_tokens = 256

    gate_logits = torch.randn(num_tokens, num_experts) * 2
    expert_indices = gate_logits.argmax(dim=-1)

    load_loss_fn = LoadBalancingLoss(num_experts)
    lb_loss = load_loss_fn(gate_logits, expert_indices)
    print(f"负载均衡损失: {lb_loss.item():.4f}")

    load_dist = torch.zeros(num_experts)
    for i in range(num_experts):
        load_dist[i] = (expert_indices == i).float().mean()
    print(f"负载分布: {load_dist.tolist()}")
    print(f"最大负载: {load_dist.max().item():.4f}, 最小负载: {load_dist.min().item():.4f}")

    print("\n辅助损失: 让门控分布均匀，避免专家坍缩")


if __name__ == "__main__":
    run_load_balancing_demo()