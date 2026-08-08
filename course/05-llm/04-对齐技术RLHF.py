"""
对齐技术 RLHF 三阶段玩具演示
============================
Stage A: SFT 监督微调 (带 loss mask, 只在 assistant 部分算 loss)
Stage B: RM 奖励建模 (Bradley-Terry pairwise loss)
Stage C: PPO 强化学习微调 (四模型: Actor/Critic/Reference/Reward, KL惩罚 + GAE + Clipped Surrogate)

所有模型均为极小 MLP / 1层 Transformer, 使用合成数据, CPU 秒级运行.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import random

# ============================================================
# 全局超参数 (全部极小化以保证 CPU 快速运行)
# ============================================================
VOCAB_SIZE = 50          # 极小词表
SEQ_LEN = 12             # 序列长度
HIDDEN_DIM = 32          # 隐藏维度
BATCH_SIZE = 4
SEED = 42

torch.manual_seed(SEED)
random.seed(SEED)

print("=" * 70)
print("RLHF 三阶段玩具演示 (极小模型 + 合成数据)")
print("=" * 70)


# ============================================================
# 工具函数: 生成合成 token 数据
# ============================================================
def make_synthetic_tokens(batch, seq_len, vocab):
    """生成 (B, T) 随机 token id, 0=pad"""
    return torch.randint(1, vocab, (batch, seq_len))


def make_loss_mask(seq_len, user_end):
    """
    构造 chat mask: [0,0,1,1,1] 形式
    user_end 前为 user(不算loss, 0), 后为 assistant(算loss, 1)
    """
    mask = torch.zeros(1, seq_len)
    mask[:, user_end:] = 1
    return mask


# ============================================================
# 基础小模型: 1层 Transformer 风格 (简化为 MLP + 位置编码)
# ============================================================
class TinyLM(nn.Module):
    """极小因果语言模型 (用 MLP 模拟 transformer)"""

    def __init__(self, vocab=VOCAB_SIZE, d=HIDDEN_DIM, t=SEQ_LEN):
        super().__init__()
        self.vocab = vocab
        self.d = d
        self.tok_emb = nn.Embedding(vocab, d, padding_idx=0)
        self.pos_emb = nn.Embedding(t, d)
        self.layers = nn.Sequential(
            nn.Linear(d, d * 2),
            nn.GELU(),
            nn.Linear(d * 2, d),
            nn.LayerNorm(d),
        )
        self.lm_head = nn.Linear(d, vocab)

    def forward(self, input_ids):
        B, T = input_ids.shape
        pos = torch.arange(T).unsqueeze(0).expand(B, -1)
        x = self.tok_emb(input_ids) + self.pos_emb(pos)
        x = self.layers(x)
        logits = self.lm_head(x)
        return logits  # (B, T, V)

    @torch.no_grad()
    def generate(self, prompt_ids, max_new=4):
        """简单贪心生成 (用于 PPO rollout)"""
        ids = prompt_ids.clone()
        for _ in range(max_new):
            logits = self(ids)[:, -1, :]
            next_tok = logits.argmax(dim=-1, keepdim=True)
            ids = torch.cat([ids, next_tok], dim=1)
        return ids


class TinyRewardBackbone(nn.Module):
    """RM 用的 backbone (与 TinyLM 共享结构但输出标量)"""

    def __init__(self, d=HIDDEN_DIM, t=SEQ_LEN):
        super().__init__()
        self.tok_emb = nn.Embedding(VOCAB_SIZE, d, padding_idx=0)
        self.pos_emb = nn.Embedding(t, d)
        self.layers = nn.Sequential(
            nn.Linear(d, d * 2),
            nn.GELU(),
            nn.Linear(d * 2, d),
            nn.LayerNorm(d),
        )
        self.reward_head = nn.Linear(d, 1)

    def forward(self, input_ids, attention_mask=None):
        B, T = input_ids.shape
        pos = torch.arange(T).unsqueeze(0).expand(B, -1)
        x = self.tok_emb(input_ids) + self.pos_emb(pos)
        x = self.layers(x)
        # 取最后一个 token 的 hidden 作为打分依据
        last_hidden = x[:, -1, :]
        reward = self.reward_head(last_hidden).squeeze(-1)
        return reward  # (B,)


# ============================================================
# Stage A: SFT 监督微调
# ============================================================
def sft_loss(logits, labels, loss_mask):
    """
    logits: (B, T, V)  模型输出
    labels: (B, T)      目标 token (= input_ids 本身, 自回归)
    loss_mask: (B, T)   1=算loss, 0=忽略 (assistant 部分为1)
    """
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()
    shift_mask = loss_mask[:, 1:].float().contiguous()

    ce = F.cross_entropy(
        shift_logits.reshape(-1, shift_logits.size(-1)),
        shift_labels.reshape(-1),
        reduction="none",
    ).view(shift_labels.size())

    loss = (ce * shift_mask).sum() / shift_mask.sum().clamp(min=1)
    return loss


def run_stage_a_sft():
    print("\n" + "=" * 70)
    print("【Stage A】SFT 监督微调 (带 loss mask)")
    print("=" * 70)

    sft_model = TinyLM()
    optimizer = torch.optim.AdamW(sft_model.parameters(), lr=1e-3)

    # 构造合成 chat 数据: 前 5 token 是 user, 后 7 是 assistant
    USER_END = 5
    user_part = make_synthetic_tokens(BATCH_SIZE, USER_END, VOCAB_SIZE)
    assistant_part = make_synthetic_tokens(BATCH_SIZE, SEQ_LEN - USER_END, VOCAB_SIZE)
    input_ids = torch.cat([user_part, assistant_part], dim=1)

    # loss mask: user 部分不算, assistant 部分算
    loss_mask = torch.zeros(BATCH_SIZE, SEQ_LEN)
    loss_mask[:, USER_END:] = 1.0

    # 错误对照: 在 user 部分也算 loss 的情况
    loss_mask_wrong = torch.ones(BATCH_SIZE, SEQ_LEN)

    print(f"- 数据形状: input_ids={input_ids.shape}, loss_mask={loss_mask.shape}")
    print(f"- User token 数={USER_END}, Assistant token 数={SEQ_LEN - USER_END}")
    print(f"- 正确 mask: user 区域=0 (不算loss), assistant 区域=1 (算loss)")
    print(f"- 错误对照: 全区域=1 (user 也算loss, 会学着模仿用户提问)")
    print()

    losses_correct = []
    losses_wrong = []

    for step in range(5):
        # 正确 SFT (mask 掉 user)
        sft_model.train()
        logits = sft_model(input_ids)
        loss_c = sft_loss(logits, input_ids, loss_mask)
        optimizer.zero_grad()
        loss_c.backward()
        optimizer.step()
        losses_correct.append(loss_c.item())

        # 对照: 用错误 mask 重算 loss 值 (不更新参数)
        with torch.no_grad():
            loss_w = sft_loss(sft_model(input_ids), input_ids, loss_mask_wrong)
            losses_wrong.append(loss_w.item())

        if step % 1 == 0:
            print(f"  Step {step:2d} | SFT loss (正确mask)={loss_c.item():.4f} "
                  f"| loss (全mask对照)={loss_w.item():.4f} "
                  f"(对照值偏大: 因为user部分也算入了)")

    print(f"\n  ✅ SFT 完成! loss 从 {losses_correct[0]:.3f} → {losses_correct[-1]:.3f}")
    print(f"  🔑 要点: 只在 assistant token 上算 loss, 防止模型学用户提问")
    return sft_model


# ============================================================
# Stage B: RM 奖励建模 (Bradley-Terry Pairwise Loss)
# ============================================================
def run_stage_b_rm(sft_model_for_init_ref):
    print("\n" + "=" * 70)
    print("【Stage B】奖励建模 RM (Bradley-Terry Pairwise Loss)")
    print("=" * 70)

    rm = TinyRewardBackbone()
    optimizer_rm = torch.optim.AdamW(rm.parameters(), lr=2e-3)

    # 构造合成偏好数据: (prompt, win_response, lose_response)
    N_PAIRS = 8
    prompts = make_synthetic_tokens(N_PAIRS, 5, VOCAB_SIZE)
    # 构造"好"回答和"坏"回答 (坏回答用更高的 token id 模拟低分特征)
    win_resp = torch.randint(1, 20, (N_PAIRS, 7))   # 偏好回答: 小id
    lose_resp = torch.randint(25, 49, (N_PAIRS, 7)) # 不偏好: 大id

    win_ids = torch.cat([prompts, win_resp], dim=1)
    lose_ids = torch.cat([prompts, lose_resp], dim=1)
    mask_w = torch.ones_like(win_ids)
    mask_l = torch.ones_like(lose_ids)

    print(f"- 偏好对数: {N_PAIRS} 对 (prompt + win_response vs prompt + lose_response)")
    print(f"- win_resp token id 范围 [1, 20], lose_resp [25, 49] (合成偏置)")
    print(f"- Bradley-Terry 目标: P(y_w≻y_l) = σ(r_w - r_l)")
    print(f"- Loss = -mean(log σ(r_w - r_l))\n")

    rw_hist, rl_hist, loss_hist = [], [], []
    for step in range(6):
        rm.train()
        r_w = rm(win_ids, mask_w)
        r_l = rm(lose_ids, mask_l)
        loss = -F.logsigmoid(r_w - r_l).mean()

        optimizer_rm.zero_grad()
        loss.backward()
        optimizer_rm.step()

        rw_hist.append(r_w.mean().item())
        rl_hist.append(r_l.mean().item())
        loss_hist.append(loss.item())

        with torch.no_grad():
            acc = (r_w > r_l).float().mean().item()

        if step % 1 == 0:
            margin = (r_w - r_l).mean().item()
            print(f"  Step {step:2d} | RM loss={loss.item():.4f} "
                  f"| r_win={r_w.mean():+.3f} | r_lose={r_l.mean():+.3f} "
                  f"| margin(r_w-r_l)={margin:+.3f} | 排序准确率={acc:.2f}")

    # 可视化: 打分差分布
    with torch.no_grad():
        diff = (r_w - r_l).cpu()
    print(f"\n  ✅ RM 训练完成!")
    print(f"  📊 最终 r_win 均值={rw_hist[-1]:+.3f}, r_lose 均值={rl_hist[-1]:+.3f}")
    print(f"  📊 打分差分布: min={diff.min():+.3f}, max={diff.max():+.3f}, mean={diff.mean():+.3f}")
    print(f"  🔑 要点: RM 学到 r(y_w) > r(y_l), 排序准确率应 > 0.8")
    return rm


# ============================================================
# Stage C: PPO 强化学习微调 (四模型架构)
# ============================================================
def compute_gae(rewards, values, gamma=1.0, lam=0.95):
    """GAE 广义优势估计 (反向递推)"""
    B, T = rewards.shape
    advantages = torch.zeros_like(rewards)
    last_gae = 0.0
    for t in reversed(range(T)):
        next_v = values[:, t + 1] if t < T - 1 else 0.0
        delta = rewards[:, t] + gamma * next_v - values[:, t]
        last_gae = delta + gamma * lam * last_gae
        advantages[:, t] = last_gae
    returns = advantages + values
    return advantages, returns


def kl_penalty_reward(logprob_actor, logprob_ref, rm_reward, beta, mask):
    """
    每 token 奖励:
      - 最后一个 token 加 RM 标量奖励
      - 每 token 减 β * KL (log π_actor - log π_ref)
    """
    B, T = logprob_actor.shape
    kl_per_token = logprob_actor - logprob_ref
    reward = torch.zeros_like(logprob_actor)
    # RM 奖励加在最后一个有效 token
    last_idx = mask.sum(dim=1).long() - 1
    last_idx = last_idx.clamp(min=0, max=T - 1)
    for i in range(B):
        reward[i, last_idx[i]] = rm_reward[i]
    # KL 惩罚分摊到每 token
    reward = reward - beta * kl_per_token * mask.float()
    return reward


def get_token_logprob(model, input_ids):
    """计算每 token 的 logprob (自回归 shift 后)"""
    logits = model(input_ids)[:, :-1, :]
    target = input_ids[:, 1:]
    logp = F.log_softmax(logits, dim=-1)
    token_lp = logp.gather(2, target.unsqueeze(-1)).squeeze(-1)
    # 左补一位 0 以对齐原长度 (第0位无前驱, 不参与)
    return F.pad(token_lp, (1, 0), value=0.0)


def ppo_clipped_loss(logprob_new, logprob_old, advantages, epsilon=0.2):
    """PPO Clipped Surrogate (不含 value loss, 演示用)"""
    ratio = (logprob_new - logprob_old).exp()
    surr1 = ratio * advantages
    surr2 = torch.clamp(ratio, 1 - epsilon, 1 + epsilon) * advantages
    return -torch.min(surr1, surr2).mean()


def run_stage_c_ppo(sft_model, rm):
    print("\n" + "=" * 70)
    print("【Stage C】PPO 强化学习微调 (四模型 Actor/Critic/Ref/RM)")
    print("=" * 70)

    # 四模型初始化
    actor = TinyLM()              # 可训练策略 (加载 SFT 权重近似)
    actor.load_state_dict(sft_model.state_dict(), strict=False)
    ref_model = TinyLM()          # Reference (冻结, = SFT 快照)
    ref_model.load_state_dict(actor.state_dict())
    for p in ref_model.parameters():
        p.requires_grad = False

    critic = nn.Sequential(       # 价值网络 (极小 MLP)
        nn.Embedding(VOCAB_SIZE, HIDDEN_DIM, padding_idx=0),
        nn.Flatten(),
        nn.Linear(HIDDEN_DIM * SEQ_LEN, HIDDEN_DIM),
        nn.GELU(),
        nn.Linear(HIDDEN_DIM, SEQ_LEN),  # 每 token 价值 V_t
    )
    reward_model = rm             # RM (Stage B 训练好的, 冻结)
    for p in reward_model.parameters():
        p.requires_grad = False

    opt_actor = torch.optim.AdamW(actor.parameters(), lr=5e-4)
    opt_critic = torch.optim.AdamW(critic.parameters(), lr=1e-3)

    BETA = 0.05   # KL 惩罚系数
    PPO_EPS = 0.2
    GAMMA = 1.0
    LAM = 0.95

    prompts = make_synthetic_tokens(BATCH_SIZE, 5, VOCAB_SIZE)
    mask = torch.ones(BATCH_SIZE, SEQ_LEN)

    print(f"- 四模型: Actor(训练) / Critic(训练) / Reference(冻结) / RM(冻结)")
    print(f"- 超参: β(KL惩罚)={BETA}, PPO ε={PPO_EPS}, GAE γ={GAMMA}, λ={LAM}")
    print(f"- Reward shaping: R_total = r_RM - β·KL(π_actor || π_ref)")
    print(f"- 对齐税示意: KL 越大 → R_total 越小 (越偏离ref越惩罚)\n")

    kl_hist, rm_hist, total_r_hist, loss_hist = [], [], [], []

    for step in range(4):
        actor.train()

        # ---- Rollout: Actor 生成 + 各模型前向 ----
        with torch.no_grad():
            responses = actor.generate(prompts, max_new=SEQ_LEN - 5)[:, :SEQ_LEN]
            pad_len = SEQ_LEN - responses.shape[1]
            if pad_len > 0:
                responses = F.pad(responses, (0, pad_len))

            lp_old = get_token_logprob(actor, responses)
            lp_ref = get_token_logprob(ref_model, responses)
            rm_r = reward_model(responses).detach()

            # 价值估计
            values = critic(responses)  # (B, T)

        # ---- KL 惩罚 reward shaping ----
        total_reward = kl_penalty_reward(lp_old, lp_ref, rm_r, BETA, mask)

        # ---- GAE 优势估计 ----
        advantages, returns = compute_gae(total_reward, values, GAMMA, LAM)
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # ---- PPO 一步更新 Actor ----
        lp_new = get_token_logprob(actor, responses)
        ppo_l = ppo_clipped_loss(lp_new, lp_old, advantages, PPO_EPS)
        opt_actor.zero_grad()
        ppo_l.backward()
        nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
        opt_actor.step()

        # ---- Critic 一步更新 ----
        values_new = critic(responses)
        value_loss = F.mse_loss(values_new, returns)
        opt_critic.zero_grad()
        value_loss.backward()
        opt_critic.step()

        # ---- 统计 ----
        with torch.no_grad():
            kl_sum = ((lp_old - lp_ref) * mask.float()).sum(dim=1).mean().item()
            rm_mean = rm_r.mean().item()
            total_r_mean = total_reward.sum(dim=1).mean().item()

        kl_hist.append(kl_sum)
        rm_hist.append(rm_mean)
        total_r_hist.append(total_r_mean)
        loss_hist.append(ppo_l.item())

        # 对齐税示意
        alignment_tax = rm_mean - total_r_mean  # KL惩罚导致的奖励减少
        print(f"  Step {step:2d} | PPO loss={ppo_l.item():.4f} | V_loss={value_loss.item():.4f}")
        print(f"           r_RM(纯奖励)={rm_mean:+.3f} | "
              f"KL散度(Σlogπ/πref)={kl_sum:+.4f} nats | "
              f"β·KL惩罚={BETA * kl_sum:+.4f}")
        print(f"           R_total(含惩罚)={total_r_mean:+.3f} | "
              f"对齐税示意(奖励减少)={alignment_tax:+.4f} "
              f"(KL越大,税越重→防偏离ref)")
        print()

    # ---- 最终汇总 ----
    print("-" * 70)
    print("📈 Stage C PPO 汇总 (4步)")
    print(f"  - RM 奖励    : {rm_hist[0]:+.3f} → {rm_hist[-1]:+.3f} "
          f"(Actor 试图提高)")
    print(f"  - KL 散度    : {kl_hist[0]:+.4f} → {kl_hist[-1]:+.4f} "
          f"(偏离 Reference 的程度)")
    print(f"  - 综合奖励   : {total_r_hist[0]:+.3f} → {total_r_hist[-1]:+.3f} "
          f"(含 KL 惩罚)")
    print()
    print("🔑 PPO 四模型要点:")
    print("  1. Actor 策略: 最大化 R_total (= r_RM - β·KL)")
    print("  2. Critic 价值: 估计每状态价值 V(s), 用于 GAE 优势计算")
    print("  3. Reference: 提供 KL 基线, 防止 Actor 偏离 SFT 太远")
    print("  4. Reward Model: 打分器, Stage B 训练好后冻结")
    print("  5. Clip(1±ε): 限制单步更新幅度, 防止策略突变")


def main():
    sft = run_stage_a_sft()
    rm = run_stage_b_rm(sft)
    run_stage_c_ppo(sft, rm)

    print("\n" + "=" * 70)
    print("🎉 RLHF 三阶段玩具演示完成!")
    print("=" * 70)
    print("总结流程:")
    print("  Stage A SFT: 教指令格式 (loss mask 只算 assistant)")
    print("  Stage B  RM: 学偏好打分 (Bradley-Terry pairwise loss)")
    print("  Stage C PPO: KL约束下最大化奖励 (GAE + Clip + 4模型)")
    print()
    print("实践提醒:")
    print("  ✅ β过小 → reward hacking (Actor骗RM,输出乱码/冗长)")
    print("  ✅ β过大 → 对齐无效 (Actor被锁死在SFT附近)")
    print("  ✅ 对齐税: KL惩罚导致能力下降, 可混合SFT loss缓解")
    print("  ✅ RM过拟合: 偏好数据少,需早停/多RM集成")


if __name__ == "__main__":
    main()
