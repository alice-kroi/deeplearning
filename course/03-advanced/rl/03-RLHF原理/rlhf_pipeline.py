import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import sys
import os
try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    HAS_MPL = False

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from reward_model import RewardModel, reward_model_loss
from ppo_clip import TinyPolicy, ppo_loss
from kl_penalty import compute_kl_penalty


def generate_preference_data(vocab_size, num_samples=50):
    data = []
    for _ in range(num_samples):
        prompt = torch.randint(1, vocab_size, (1, 5))
        y_win = torch.randint(1, vocab_size, (1, 8))
        y_lose = torch.randint(1, vocab_size, (1, 8))
        data.append((prompt, y_win, y_lose))
    return data


def train_reward_model():
    print("=== 奖励模型训练 ===")
    vocab_size = 32
    embed_dim, hidden = 16, 32
    rm = RewardModel(vocab_size, embed_dim, hidden)
    optimizer = optim.Adam(rm.parameters(), lr=0.001)
    data = generate_preference_data(vocab_size, 50)
    losses = []
    for epoch in range(20):
        total_loss = 0.0
        for prompt, y_win, y_lose in data:
            loss = reward_model_loss(rm, prompt, y_win, y_lose)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        avg_loss = total_loss / len(data)
        losses.append(avg_loss)
        if (epoch + 1) % 5 == 0:
            print(f"  Epoch {epoch + 1}, Loss: {avg_loss:.4f}")
    return rm


def train_policy_with_rlhf(rm):
    print("\n=== RLHF 策略优化 ===")
    vocab_size = 32
    embed_dim, hidden = 16, 32
    policy = TinyPolicy(vocab_size, embed_dim, hidden)
    ref_policy = TinyPolicy(vocab_size, embed_dim, hidden)
    ref_policy.load_state_dict(policy.state_dict())
    ref_policy.eval()

    optimizer = optim.Adam(policy.parameters(), lr=0.0005)
    beta = 0.1
    eps_clip = 0.2
    rewards = []

    for epoch in range(30):
        total_reward = 0.0
        for _ in range(10):
            prompt = torch.randint(1, vocab_size, (1, 5))
            response = policy.sample(prompt, max_len=5)
            full_seq = torch.cat([prompt, response], dim=1)

            with torch.no_grad():
                r = rm(full_seq).item()

            log_prob_current = policy.log_prob(full_seq)
            with torch.no_grad():
                log_prob_ref = ref_policy.log_prob(full_seq)

            kl = (log_prob_current - log_prob_ref).mean()
            final_reward = r - beta * kl.item()

            log_ratio = log_prob_current - log_prob_ref
            advantage = torch.tensor([final_reward])

            loss = ppo_loss(log_ratio, advantage, eps_clip)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_reward += final_reward
        avg_reward = total_reward / 10
        rewards.append(avg_reward)
        if (epoch + 1) % 10 == 0:
            print(f"  Epoch {epoch + 1}, 平均奖励: {avg_reward:.4f}")

    if HAS_MPL:
        plt.figure(figsize=(8, 4))
        plt.plot(rewards, 'g-')
        plt.xlabel('Epoch')
        plt.ylabel('平均奖励')
        plt.title('RLHF 训练奖励')
        plt.grid(True)
        plt.savefig('rlhf_rewards.png', dpi=100, bbox_inches='tight')
        print("\n  训练曲线已保存: rlhf_rewards.png")
        plt.close()


def main():
    print("=" * 60)
    print("  RLHF 原理 — 完整演示")
    print("=" * 60)
    print("\n【1】奖励模型训练")
    print("=" * 60)
    rm = train_reward_model()

    print("\n【2】RLHF 策略优化")
    print("=" * 60)
    train_policy_with_rlhf(rm)

    print("\n" + "=" * 60)
    print("  所有演示完成！")
    print("=" * 60)


if __name__ == "__main__":
    main()