"""RLHF 原理演示：奖励模型训练 + 简化 PPO 策略优化。
运行：python 03-RLHF原理.py
依赖：torch（CPU 即可，秒级运行）
"""
import random

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------- 1. 奖励模型 ----------
class RewardModel(nn.Module):
    """把 prompt + response 编码为标量奖励。"""

    def __init__(self, vocab_size, embed_dim, hidden):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, embed_dim)
        self.net = nn.Sequential(
            nn.Linear(embed_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, tokens):
        # tokens: (B, L) -> (B,) 标量
        x = self.emb(tokens).mean(dim=1)
        return self.net(x).squeeze(-1)


def reward_model_loss(rm, prompt, y_win, y_lose):
    """Bradley-Terry 损失：让 r(y_win) > r(y_lose)。"""
    r_win = rm(torch.cat([prompt, y_win], dim=1))
    r_lose = rm(torch.cat([prompt, y_lose], dim=1))
    return -F.logsigmoid(r_win - r_lose).mean()


# ---------- 2. 简化策略（语言模型） ----------
class TinyPolicy(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden):
        super().__init__()
        self.vocab_size = vocab_size
        self.emb = nn.Embedding(vocab_size, embed_dim)
        self.rnn = nn.GRU(embed_dim, hidden, batch_first=True)
        self.head = nn.Linear(hidden, vocab_size)

    def forward(self, tokens):
        x = self.emb(tokens)
        h, _ = self.rnn(x)
        return self.head(h)  # (B, L, vocab)

    def log_prob(self, tokens, prompt_len):
        """计算生成部分的 log 概率（简化）。"""
        logits = self.forward(tokens[:, :-1])
        target = tokens[:, prompt_len:]
        # 取生成部分对应位置的 logits
        gen_logits = logits[:, prompt_len - 1 :, :]
        log_probs = F.log_softmax(gen_logits, dim=-1)
        # 收集目标 token 的 log prob
        lp = log_probs.gather(2, target.unsqueeze(-1)).squeeze(-1)
        return lp.sum(dim=1)  # (B,) 序列总 log prob

    def sample(self, prompt, max_len=4):
        """贪心采样生成回答。"""
        out = prompt
        for _ in range(max_len):
            logits = self.forward(out)[:, -1, :]
            nxt = logits.argmax(dim=-1, keepdim=True)
            out = torch.cat([out, nxt], dim=1)
        return out  # 返回完整序列


# ---------- 3. 合成偏好数据 ----------
def make_preference_data(vocab_size=10, n_samples=50):
    """生成合成偏好数据：
    好回答: 包含 token 5,6 (高质量 token)
    差回答: 包含 token 1,2 (低质量 token)
    """
    data = []
    for _ in range(n_samples):
        # prompt: 随机 2 个 token
        prompt = torch.randint(0, vocab_size, (1, 2))
        # 好回答：含高质量 token
        y_win = torch.tensor([[random.choice([5, 6, 7]), random.choice([5, 6, 7])]])
        # 差回答：含低质量 token
        y_lose = torch.tensor([[random.choice([1, 2, 3]), random.choice([1, 2, 3])]])
        data.append((prompt, y_win, y_lose))
    return data


def main():
    random.seed(0)
    torch.manual_seed(0)

    vocab_size = 10
    embed_dim = 16
    hidden = 32

    print("=" * 60)
    print("1. 奖励模型训练（合成偏好数据）")
    rm = RewardModel(vocab_size, embed_dim, hidden)
    opt_rm = torch.optim.Adam(rm.parameters(), lr=1e-2)

    pref_data = make_preference_data(vocab_size, n_samples=50)
    print(f"  偏好数据样本数: {len(pref_data)}")
    print(f"  好回答含 token 5,6,7; 差回答含 token 1,2,3")

    for epoch in range(50):
        random.shuffle(pref_data)
        total_loss = 0.0
        correct = 0
        for prompt, y_win, y_lose in pref_data:
            loss = reward_model_loss(rm, prompt, y_win, y_lose)
            opt_rm.zero_grad()
            loss.backward()
            opt_rm.step()
            total_loss += loss.item()
            # 检查 r(y_win) > r(y_lose)
            with torch.no_grad():
                r_w = rm(torch.cat([prompt, y_win], dim=1))
                r_l = rm(torch.cat([prompt, y_lose], dim=1))
                if r_w > r_l:
                    correct += 1
        if epoch % 10 == 0 or epoch == 49:
            print(
                f"  epoch {epoch:2d}  loss={total_loss/len(pref_data):.4f}  "
                f"准确率={correct/len(pref_data):.3f}"
            )

    # 验证奖励模型
    print("\n  奖励模型验证:")
    with torch.no_grad():
        test_prompt = torch.tensor([[0, 1]])
        for desc, tokens in [
            ("高质量回答 [5,6]", torch.tensor([[5, 6]])),
            ("中质量回答 [4,4]", torch.tensor([[4, 4]])),
            ("低质量回答 [1,2]", torch.tensor([[1, 2]])),
        ]:
            r = rm(torch.cat([test_prompt, tokens], dim=1))
            print(f"    {desc}: reward = {r.item():.3f}")

    print("=" * 60)
    print("2. 简化 PPO 策略优化")
    policy = TinyPolicy(vocab_size, embed_dim, hidden)
    # 冻结一个 SFT 策略作为参考
    sft_policy = TinyPolicy(vocab_size, embed_dim, hidden)
    sft_policy.load_state_dict(policy.state_dict())
    for p in sft_policy.parameters():
        p.requires_grad = False

    opt_p = torch.optim.Adam(policy.parameters(), lr=1e-3)
    beta = 0.05  # KL 惩罚系数

    for step in range(100):
        # 随机生成 prompt
        prompt = torch.randint(0, vocab_size, (4, 2))
        # 采样回答
        sequences = []
        for i in range(4):
            seq = policy.sample(prompt[i : i + 1], max_len=2)
            sequences.append(seq[0])
        seqs = torch.stack(sequences)  # (4, 4) prompt(2) + response(2)

        # 计算奖励
        with torch.no_grad():
            rewards = rm(seqs)  # (4,)

        # 计算 KL 惩罚（用 log prob 比值）
        log_p_new = policy.log_prob(seqs, prompt_len=2)
        with torch.no_grad():
            log_p_old = sft_policy.log_prob(seqs, prompt_len=2)
        kl = (log_p_new - log_p_old).mean()
        final_rewards = rewards - beta * kl

        # 简化 PPO：直接最大化 final_rewards（去掉 clip 简化）
        # 用 log_p_new 作为优势加权
        advantage = (final_rewards - final_rewards.mean()) / (final_rewards.std() + 1e-8)
        loss = -(log_p_new * advantage).mean()

        opt_p.zero_grad()
        loss.backward()
        opt_p.step()

        if step % 20 == 0 or step == 99:
            # 评估：生成回答的平均奖励
            with torch.no_grad():
                test_prompt = torch.randint(0, vocab_size, (10, 2))
                test_seqs = []
                for i in range(10):
                    s = policy.sample(test_prompt[i : i + 1], max_len=2)
                    test_seqs.append(s[0])
                test_seqs = torch.stack(test_seqs)
                avg_r = rm(test_seqs).mean().item()
                # 查看生成 token 分布
                gen_tokens = test_seqs[:, 2:].flatten().tolist()
                high_quality = sum(1 for t in gen_tokens if t in [5, 6, 7])
                low_quality = sum(1 for t in gen_tokens if t in [1, 2, 3])
            print(
                f"  step {step:3d}  loss={loss.item():.4f}  avg_reward={avg_r:.3f}  "
                f"高质量token={high_quality}/20  低质量token={low_quality}/20"
            )

    print("=" * 60)
    print("3. 训练前后对比")
    with torch.no_grad():
        test_prompt = torch.randint(0, vocab_size, (5, 2))
        print("  训练前 SFT 策略生成的 token:")
        sft_seqs = []
        for i in range(5):
            s = sft_policy.sample(test_prompt[i : i + 1], max_len=2)
            sft_seqs.append(s[0])
        sft_seqs = torch.stack(sft_seqs)
        print(f"    {sft_seqs[:, 2:].tolist()}")
        print(f"    平均奖励: {rm(sft_seqs).mean().item():.3f}")

        print("  训练后 RLHF 策略生成的 token:")
        rl_seqs = []
        for i in range(5):
            s = policy.sample(test_prompt[i : i + 1], max_len=2)
            rl_seqs.append(s[0])
        rl_seqs = torch.stack(rl_seqs)
        print(f"    {rl_seqs[:, 2:].tolist()}")
        print(f"    平均奖励: {rm(rl_seqs).mean().item():.3f}")

    print("=" * 60)
    print("演示完成 ✓  RLHF 流程（RM 训练 + PPO 微调）已运行")
    print("注: 真实 RLHF 在大语言模型上训练，本 demo 用极小模型演示原理")


if __name__ == "__main__":
    main()
