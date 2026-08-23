import torch
import torch.nn.functional as F


def compute_kl_penalty(logprobs_current: torch.Tensor, logprobs_reference: torch.Tensor) -> torch.Tensor:
    ratio = logprobs_current - logprobs_reference
    penalty = (ratio.exp() - 1 - ratio).mean()
    return penalty


def kl_reward_shaping(reward: torch.Tensor, kl_penalty: torch.Tensor,
                      kl_coef: float = 0.1) -> torch.Tensor:
    return reward - kl_coef * kl_penalty


def run_kl_penalty_demo():
    print("=" * 60)
    print("KL 惩罚奖励塑形演示")
    print("=" * 60)

    torch.manual_seed(42)
    logp_current = F.log_softmax(torch.randn(4, 10), dim=-1)
    logp_ref = F.log_softmax(torch.randn(4, 10), dim=-1)

    kl = compute_kl_penalty(logp_current, logp_ref)
    print(f"KL 散度惩罚: {kl.item():.4f}")

    base_reward = torch.tensor([1.5, 0.8, -0.2, 1.2])
    shaped = kl_reward_shaping(base_reward, kl.item(), kl_coef=0.1)
    print(f"原始奖励: {base_reward.tolist()}")
    print(f"塑形奖励: {shaped.tolist()}")
    print("\nKL 惩罚: 约束 policy 不偏离 reference 太远")


if __name__ == "__main__":
    run_kl_penalty_demo()