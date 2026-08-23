import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_gae(rewards: torch.Tensor, values: torch.Tensor,
                gamma: float = 0.99, lam: float = 0.95) -> torch.Tensor:
    T = len(rewards)
    advantages = torch.zeros(T)
    last_gae = 0
    for t in reversed(range(T)):
        delta = rewards[t] + gamma * values[t + 1] - values[t] if t < T - 1 else rewards[t] - values[t]
        advantages[t] = last_gae = delta + gamma * lam * last_gae
    return advantages


def ppo_loss(log_ratio: torch.Tensor, advantages: torch.Tensor,
             values: torch.Tensor, returns: torch.Tensor,
             clip_eps: float = 0.2, vf_coef: float = 0.5) -> dict:
    surr1 = log_ratio * advantages
    surr2 = log_ratio.clamp(1 - clip_eps, 1 + clip_eps) * advantages
    policy_loss = -torch.min(surr1, surr2).mean()
    value_loss = F.mse_loss(values, returns)
    return {"policy_loss": policy_loss, "value_loss": value_loss}


def run_ppo_demo():
    print("=" * 60)
    print("PPO (Proximal Policy Optimization) 演示")
    print("=" * 60)

    torch.manual_seed(42)
    T = 20
    log_ratio = torch.randn(T) * 0.1
    advantages = torch.randn(T)
    values = torch.randn(T)
    returns = advantages + values

    loss = ppo_loss(log_ratio, advantages, values, returns)
    print(f"PPO Loss: policy={loss['policy_loss'].item():.4f}, value={loss['value_loss'].item():.4f}")

    rewards = torch.randn(T)
    values_ext = torch.randn(T + 1)
    gae = compute_gae(rewards, values_ext)
    print(f"GAE 计算: 均值={gae.mean().item():.4f}, 标准差={gae.std().item():.4f}")
    print("\nPPO: 剪切目标 + GAE + 价值函数，稳定 RL 训练")


if __name__ == "__main__":
    run_ppo_demo()