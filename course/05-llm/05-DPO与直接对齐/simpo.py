import torch
import torch.nn.functional as F


def simpo_loss(policy_chosen_logp: torch.Tensor, policy_rejected_logp: torch.Tensor,
               omega: float = 1.0) -> torch.Tensor:
    return -F.logsigmoid(omega * (policy_chosen_logp - policy_rejected_logp)).mean()


def run_simpo_demo():
    print("=" * 60)
    print("SimPO (Reference-free) 演示")
    print("=" * 60)

    torch.manual_seed(42)
    pc = torch.randn(4) * 2
    pr = torch.randn(4) * 2

    loss = simpo_loss(pc, pr)
    print(f"SimPO Loss: {loss.item():.4f}")
    for w in [0.5, 1.0, 2.0]:
        l = simpo_loss(pc, pr, omega=w)
        print(f"  omega={w}: loss={l.item():.4f}")
    print("\nSimPO: 无需参考模型，更高效")


if __name__ == "__main__":
    run_simpo_demo()