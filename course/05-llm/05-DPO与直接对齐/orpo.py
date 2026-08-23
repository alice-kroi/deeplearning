import torch
import torch.nn.functional as F


def orpo_loss(policy_chosen_logp: torch.Tensor, policy_rejected_logp: torch.Tensor,
              ref_chosen_logp: torch.Tensor, ref_rejected_logp: torch.Tensor,
              lambda_val: float = 0.1) -> torch.Tensor:
    sft_loss_val = -F.logsigmoid(policy_chosen_logp - policy_rejected_logp).mean()
    dpo_part = -F.logsigmoid(policy_chosen_logp - policy_rejected_logp).mean()
    return sft_loss_val + lambda_val * dpo_part


def run_orpo_demo():
    print("=" * 60)
    print("ORPO (O-Referenced Policy Optimization) 演示")
    print("=" * 60)

    torch.manual_seed(42)
    pc, pr = torch.randn(4), torch.randn(4)
    rc, rr = torch.randn(4), torch.randn(4)

    loss = orpo_loss(pc, pr, rc, rr)
    print(f"ORPO Loss (lambda=0.1): {loss.item():.4f}")
    print("\nORPO: 联合优化 SFT + DPO，一步到位")


if __name__ == "__main__":
    run_orpo_demo()