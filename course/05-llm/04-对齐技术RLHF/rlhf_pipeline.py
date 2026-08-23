import torch
import torch.nn as nn
import torch.nn.functional as F
import sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sft import SmallGPT, sft_loss
from reward_model import RewardModel, bradley_terry_loss
from ppo import ppo_loss, compute_gae
from kl_penalty import compute_kl_penalty


def run_rlhf_pipeline():
    print("=" * 60)
    print("完整 RLHF 流水线演示")
    print("=" * 60)

    torch.manual_seed(42)
    policy = SmallGPT()
    ref = SmallGPT()
    ref.load_state_dict(policy.state_dict())
    reward_model = RewardModel()

    x = torch.randint(0, 500, (4, 16))
    y = torch.randint(0, 500, (4, 16))

    print("\n阶段 1: SFT 训练...")
    opt_sft = torch.optim.AdamW(policy.parameters(), lr=0.001)
    for step in range(3):
        logits = policy(x)
        loss = sft_loss(logits, y)
        opt_sft.zero_grad()
        loss.backward()
        opt_sft.step()
        print(f"  SFT Step {step}: loss={loss.item():.4f}")

    print("\n阶段 2: 奖励模型训练...")
    opt_rm = torch.optim.AdamW(reward_model.parameters(), lr=0.001)
    hidden_chosen = torch.randn(4, 64)
    hidden_rejected = torch.randn(4, 64)
    for step in range(3):
        s_c = reward_model(hidden_chosen)
        s_r = reward_model(hidden_rejected)
        loss_rm = bradley_terry_loss(s_c, s_r)
        opt_rm.zero_grad()
        loss_rm.backward()
        opt_rm.step()
        print(f"  RM Step {step}: loss={loss_rm.item():.4f}")

    print("\n阶段 3: PPO 对齐...")
    opt_ppo = torch.optim.AdamW(policy.parameters(), lr=0.0005)
    for step in range(3):
        logits = policy(x)
        ref_logits = ref(x)
        log_probs = F.log_softmax(logits, dim=-1)
        ref_log_probs = F.log_softmax(ref_logits, dim=-1)
        kl = compute_kl_penalty(log_probs.view(-1, log_probs.size(-1)),
                                ref_log_probs.view(-1, ref_log_probs.size(-1)))
        rewards = reward_model(hidden_chosen) - 0.1 * kl
        print(f"  PPO Step {step}: kl={kl.item():.4f}, reward={rewards.mean().item():.4f}")

    print("\nRLHF 流水线: SFT → RM → PPO")


if __name__ == "__main__":
    run_rlhf_pipeline()