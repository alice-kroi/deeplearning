import torch
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from reward_model import RewardModel, reward_model_loss
from ppo_clip import TinyPolicy, ppo_loss
from kl_penalty import compute_kl_penalty
from rlhf_pipeline import train_reward_model, train_policy_with_rlhf


def main():
    print("=" * 60)
    print("  RLHF 原理 — 完整演示")
    print("=" * 60)
    print("\n【1】奖励模型")
    print("=" * 60)
    vocab_size, embed_dim, hidden = 32, 16, 32
    rm = RewardModel(vocab_size, embed_dim, hidden)
    total_params = sum(p.numel() for p in rm.parameters())
    print(f"  奖励模型参数量: {total_params:,}")
    prompt = torch.randint(1, vocab_size, (2, 5))
    y_win = torch.randint(1, vocab_size, (2, 8))
    y_lose = torch.randint(1, vocab_size, (2, 8))
    loss = reward_model_loss(rm, prompt, y_win, y_lose)
    print(f"  Bradley-Terry 损失: {loss.item():.4f}")

    print("\n【2】PPO  clipped 损失")
    print("=" * 60)
    policy = TinyPolicy(vocab_size, embed_dim, hidden)
    tokens = torch.randint(1, vocab_size, (2, 10))
    log_ratio = torch.randn(2) * 0.1
    advantage = torch.randn(2)
    loss = ppo_loss(log_ratio, advantage)
    print(f"  PPO clipped 损失: {loss.item():.4f}")

    print("\n【3】KL 惩罚")
    print("=" * 60)
    log_probs_current = torch.randn(2, 10, vocab_size)
    log_probs_reference = torch.randn(2, 10, vocab_size)
    kl = compute_kl_penalty(log_probs_current, log_probs_reference)
    print(f"  KL 散度: {kl.item():.4f}")

    print("\n【4】完整 RLHF 流程")
    print("=" * 60)
    rm = train_reward_model()
    train_policy_with_rlhf(rm)

    print("\n" + "=" * 60)
    print("  所有演示完成！")
    print("=" * 60)


if __name__ == "__main__":
    main()