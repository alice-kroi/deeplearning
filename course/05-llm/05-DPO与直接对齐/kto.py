import torch
import torch.nn.functional as F


def kto_loss(policy_chosen_logp: torch.Tensor, policy_rejected_logp: torch.Tensor,
             ref_chosen_logp: torch.Tensor, ref_rejected_logp: torch.Tensor,
             beta: float = 0.1) -> torch.Tensor:
    chosen_ratio = policy_chosen_logp - ref_chosen_logp
    rejected_ratio = policy_rejected_logp - ref_rejected_logp
    return -F.logsigmoid(beta * (chosen_ratio - rejected_ratio)).mean()


def run_kto_demo():
    print("=" * 60)
    print("KTO (Kahneman-Tversky) 演示")
    print("=" * 60)

    torch.manual_seed(42)
    pc, pr = torch.randn(4), torch.randn(4)
    rc, rr = torch.randn(4), torch.randn(4)

    loss = kto_loss(pc, pr, rc, rr)
    print(f"KTO Loss (beta=0.1): {loss.item():.4f}")
    print("\nKTO: 基于前景理论，每个样本独立评估")


if __name__ == "__main__":
    run_kto_demo()