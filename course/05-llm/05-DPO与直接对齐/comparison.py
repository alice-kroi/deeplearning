import torch
import torch.nn.functional as F


def simpo_loss(policy_chosen_logp: torch.Tensor, policy_rejected_logp: torch.Tensor,
               omega: float = 1.0) -> torch.Tensor:
    return -F.logsigmoid(omega * (policy_chosen_logp - policy_rejected_logp)).mean()


def kto_loss(policy_chosen_logp: torch.Tensor, policy_rejected_logp: torch.Tensor,
             ref_chosen_logp: torch.Tensor, ref_rejected_logp: torch.Tensor,
             beta: float = 0.1) -> torch.Tensor:
    chosen_ratio = policy_chosen_logp - ref_chosen_logp
    rejected_ratio = policy_rejected_logp - ref_rejected_logp
    return -F.logsigmoid(beta * (chosen_ratio - rejected_ratio)).mean()


def ipo_loss(policy_chosen_logp: torch.Tensor, policy_rejected_logp: torch.Tensor,
             ref_chosen_logp: torch.Tensor, ref_rejected_logp: torch.Tensor,
             beta: float = 0.1) -> torch.Tensor:
    ratio = (policy_chosen_logp - policy_rejected_logp) - (ref_chosen_logp - ref_rejected_logp)
    return ((ratio - 1 / (2 * beta)).exp() - 1).mean() + 0.5


def orpo_loss(policy_chosen_logp: torch.Tensor, policy_rejected_logp: torch.Tensor,
              ratio_chosen: torch.Tensor, ratio_rejected: torch.Tensor,
             lambda_val: float = 0.1) -> torch.Tensor:
    return -F.logsigmoid(policy_chosen_logp - policy_rejected_logp).mean() + \
           lambda_val * ((policy_chosen_logp - ratio_chosen).pow(2) +
                         (policy_rejected_logp - ratio_rejected).pow(2)).mean()


def run_comparison():
    print("=" * 60)
    print("直接对齐方法对比")
    print("=" * 60)

    torch.manual_seed(42)
    pc, pr = torch.randn(4), torch.randn(4)
    rc, rr = torch.randn(4), torch.randn(4)

    losses = {
        "SimPO": simpo_loss(pc, pr).item(),
        "DPO": -F.logsigmoid(0.1 * ((pc - pr) - (rc - rr))).mean().item(),
        "KTO": kto_loss(pc, pr, rc, rr).item(),
        "IPO": ipo_loss(pc, pr, rc, rr).item(),
        "ORPO": orpo_loss(pc, pr, rc, rr).item(),
    }

    for name, loss in losses.items():
        print(f"  {name}: loss={loss:.4f}")

    print("\n方法对比:")
    print("  SimPO: 无参考模型，用长度归一化")
    print("  DPO:  隐式奖励=beta*(pol-ref)差")
    print("  KTO:  每个样本独立对比")
    print("  IPO:  用 log-ratio 替代 MSE")
    print("  ORPO: 结合 DPO + SFT")


if __name__ == "__main__":
    run_comparison()