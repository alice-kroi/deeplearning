import torch
import torch.nn.functional as F
from typing import Optional


def dpo_loss(policy_chosen_logp: torch.Tensor, policy_rejected_logp: torch.Tensor,
             ref_chosen_logp: torch.Tensor, ref_rejected_logp: torch.Tensor,
             beta: float = 0.1) -> torch.Tensor:
    policy_ratio = policy_chosen_logp - policy_rejected_logp
    ref_ratio = ref_chosen_logp - ref_rejected_logp
    ratio = policy_ratio - ref_ratio
    loss = -F.logsigmoid(beta * ratio).mean()
    return loss


def run_dpo_loss_demo():
    print("=" * 60)
    print("DPO 损失演示")
    print("=" * 60)

    torch.manual_seed(42)
    pol_chosen = torch.randn(4) * 2
    pol_rejected = torch.randn(4) * 2
    ref_chosen = torch.randn(4) * 2
    ref_rejected = torch.randn(4) * 2

    loss = dpo_loss(pol_chosen, pol_rejected, ref_chosen, ref_rejected, beta=0.1)
    print(f"DPO Loss (beta=0.1): {loss.item():.4f}")

    for beta in [0.01, 0.1, 1.0]:
        l = dpo_loss(pol_chosen, pol_rejected, ref_chosen, ref_rejected, beta)
        print(f"  beta={beta}: loss={l.item():.4f}")

    print("\nDPO: 直接优化偏好，无需奖励模型和 PPO")


if __name__ == "__main__":
    run_dpo_loss_demo()