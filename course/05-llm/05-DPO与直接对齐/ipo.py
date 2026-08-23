import torch
import torch.nn.functional as F


def ipo_loss(policy_chosen_logp: torch.Tensor, policy_rejected_logp: torch.Tensor,
             ref_chosen_logp: torch.Tensor, ref_rejected_logp: torch.Tensor,
             beta: float = 0.1) -> torch.Tensor:
    ratio = (policy_chosen_logp - policy_rejected_logp) - (ref_chosen_logp - ref_rejected_logp)
    return ((ratio - 1 / (2 * beta)).exp() - 1).mean() + 0.5


def run_ipo_demo():
    print("=" * 60)
    print("IPO (恒等偏好优化) 演示")
    print("=" * 60)

    torch.manual_seed(42)
    pc, pr = torch.randn(4), torch.randn(4)
    rc, rr = torch.randn(4), torch.randn(4)

    loss = ipo_loss(pc, pr, rc, rr)
    print(f"IPO Loss (beta=0.1): {loss.item():.4f}")
    print("\nIPO: 用指数函数替代 log-sigmoid，恒等映射")


if __name__ == "__main__":
    run_ipo_demo()