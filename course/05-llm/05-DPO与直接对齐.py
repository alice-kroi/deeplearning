"""
DPO 与直接对齐：五种损失对比演示
===================================
(a) get_response_logprob: 完整 logprob 计算 (自回归 shift, response mask)
(b) DPO: 有参考模型 + β 约束
(c) SimPO: 无参考 + 长度归一 + margin
(d) KTO: 非成对二元反馈 + 损失厌恶
(e) IPO: 等周约束抗过拟合
(f) ORPO: SFT + OddsRatio 单阶段融合

合成偏好数据上对比各损失随 β 的变化, 演示参考模型的作用.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import random

# ============================================================
# 全局超参数
# ============================================================
VOCAB_SIZE = 50
SEQ_LEN = 14
PROMPT_LEN = 5
HIDDEN_DIM = 48
BATCH_SIZE = 6
SEED = 42

torch.manual_seed(SEED)
random.seed(SEED)

print("=" * 72)
print("DPO 与直接对齐：DPO / SimPO / KTO / IPO / ORPO 五损失对比")
print("=" * 72)


# ============================================================
# 极小语言模型 (与 RLHF 课程兼容)
# ============================================================
class TinyPolicy(nn.Module):
    def __init__(self, vocab=VOCAB_SIZE, d=HIDDEN_DIM, t=SEQ_LEN):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab, d, padding_idx=0)
        self.pos_emb = nn.Embedding(t, d)
        self.net = nn.Sequential(
            nn.Linear(d, d * 2), nn.GELU(),
            nn.Linear(d * 2, d), nn.LayerNorm(d),
        )
        self.lm_head = nn.Linear(d, vocab)

    def forward(self, input_ids):
        B, T = input_ids.shape
        pos = torch.arange(T).unsqueeze(0).expand(B, -1)
        x = self.tok_emb(input_ids) + self.pos_emb(pos)
        x = self.net(x)
        return self.lm_head(x)  # (B, T, V)


# ============================================================
# (a) 完整 logprob 计算函数 (因果掩码 + response mask)
# ============================================================
def get_response_logprob(model, input_ids, response_mask):
    """
    计算 response 部分的 token 级 logprob 总和 (单样本维度)

    参数:
      input_ids: (B, T)  prompt + response 拼接
      response_mask: (B, T)  1=response token, 0=prompt/pad

    返回:
      logprob_sum: (B,)  每个样本 response 部分的 logprob 之和
      token_logprob: (B, T)  每个位置的 logprob (prompt 部分为 0)
      resp_len: (B,)  response token 数
    """
    # 因果 shift: 第 t 位的 logits 预测第 t+1 位 token
    logits = model(input_ids)[:, :-1, :]        # (B, T-1, V)
    target = input_ids[:, 1:]                    # (B, T-1)
    logprobs = F.log_softmax(logits, dim=-1)     # 数值稳定: 不用 log(softmax)

    # 取目标 token 对应的 logprob
    token_lp = logprobs.gather(2, target.unsqueeze(-1)).squeeze(-1)  # (B, T-1)

    # mask 同样 shift (第 0 位没有前驱, 第1位对应预测第1位 → mask 从第1位开始)
    mask_shifted = response_mask[:, 1:].float()  # (B, T-1)
    resp_lp = (token_lp * mask_shifted).sum(dim=1)   # (B,)

    # 返回 (B,) 的总 logprob + 每 token 对齐后的 (B, T) + 长度
    token_lp_padded = F.pad(token_lp * mask_shifted, (1, 0), value=0.0)
    resp_len = mask_shifted.sum(dim=1)
    return resp_lp, token_lp_padded, resp_len


# ============================================================
# (b) DPO 损失 (有参考模型)
# ============================================================
def dpo_loss_fn(logp_w, logp_l, ref_logp_w, ref_logp_l, beta):
    """
    隐式奖励: r̂ = β * (log π_θ - log π_ref)
    Loss = -mean(log σ(r̂_w - r̂_l))
    """
    r_w = beta * (logp_w - ref_logp_w)
    r_l = beta * (logp_l - ref_logp_l)
    loss = -F.logsigmoid(r_w - r_l).mean()
    return loss, r_w, r_l


# ============================================================
# (c) SimPO 损失 (无参考模型, 长度归一 + margin)
# ============================================================
def simpo_loss_fn(logp_w, logp_l, len_w, len_l, beta, gamma):
    """
    SimPO: 无参考, 长度归一化隐式奖励 + margin γ
    r̂_SimPO = (β / |y|) * log π_θ(y|x)
    Loss = -mean(log σ(r̂_w - r̂_l - γ))
    """
    r_w = beta * logp_w / len_w.clamp(min=1)
    r_l = beta * logp_l / len_l.clamp(min=1)
    loss = -F.logsigmoid(r_w - r_l - gamma).mean()
    return loss, r_w, r_l


# ============================================================
# (d) KTO 损失 (非成对二元反馈, 前景理论)
# ============================================================
def kto_loss_fn(logp, ref_logp, beta, labels, lam=1.5):
    """
    KTO: 非成对, label=1( desirable ), label=0( undesirable )
    z_ref: 用 batch 内隐式奖励均值作锚点
    损失厌恶: 坏样本权重 λ > 1
    """
    r = beta * (logp - ref_logp)
    z_ref = r.detach().mean()

    # 好样本: 希望 r > z_ref → -logsigmoid(r - z_ref)
    # 坏样本: 希望 r < z_ref → -logsigmoid(z_ref - r) * λ
    loss_pos = -F.logsigmoid(r - z_ref) * labels
    loss_neg = -F.logsigmoid(z_ref - r) * (1 - labels) * lam
    return (loss_pos + loss_neg).mean(), r, z_ref


# ============================================================
# (e) IPO 损失 (等周约束抗过拟合)
# ============================================================
def ipo_loss_fn(logp_w, logp_l, ref_logp_w, ref_logp_l, beta):
    """
    IPO: 不鼓励无限放大 r_w - r_l, 而是逼近目标 1/(2β)
    Loss = mean( (r_w - r_l - 1/(2β))^2 )
    """
    r_w = beta * (logp_w - ref_logp_w)
    r_l = beta * (logp_l - ref_logp_l)
    target = 1.0 / (2 * beta)
    loss = ((r_w - r_l - target) ** 2).mean()
    return loss, r_w, r_l


# ============================================================
# (f) ORPO 损失 (SFT + OddsRatio 单阶段, 无参考)
# ============================================================
def orpo_loss_fn(policy, chosen_ids, chosen_mask, rejected_ids, rejected_mask, lam):
    """
    ORPO = SFT_loss(chosen) + λ * (-log σ( log_odds(chosen) - log_odds(rejected) ))
    无需参考模型, 单阶段融合 SFT 与偏好对齐
    """
    # (1) SFT loss on chosen
    logits_c = policy(chosen_ids)[:, :-1, :]
    target_c = chosen_ids[:, 1:]
    ce = F.cross_entropy(
        logits_c.reshape(-1, logits_c.size(-1)),
        target_c.reshape(-1),
        reduction="none",
    ).view(target_c.size())
    mask_c = chosen_mask[:, 1:].float()
    sft_loss = (ce * mask_c).sum() / mask_c.sum().clamp(min=1)

    # (2) logprob 用于 odds ratio
    with torch.no_grad():
        logp_c, _, _ = get_response_logprob(policy, chosen_ids, chosen_mask)
        logp_r, _, _ = get_response_logprob(policy, rejected_ids, rejected_mask)

    # log odds ≈ logp - log(1 - exp(logp)), clamp 防数值溢出
    p_c = torch.exp(logp_c.clamp(max=-1e-6))
    p_r = torch.exp(logp_r.clamp(max=-1e-6))
    log_odds_c = logp_c - torch.log1p(-p_c.clamp(max=0.9999))
    log_odds_r = logp_r - torch.log1p(-p_r.clamp(max=0.9999))

    # Odds Ratio 惩罚项
    or_penalty = -F.logsigmoid(log_odds_c - log_odds_r).mean()
    return sft_loss + lam * or_penalty, sft_loss.item(), or_penalty.item()


# ============================================================
# 构造合成偏好数据
# ============================================================
def build_synthetic_preference_data(n=BATCH_SIZE):
    """
    返回成对偏好数据 + 非成对二元数据
    chosen: 用较小 token id 模拟"偏好"特征
    rejected: 较大 token id 模拟"不偏好"
    """
    prompts = torch.randint(1, VOCAB_SIZE, (n, PROMPT_LEN))
    resp_len = SEQ_LEN - PROMPT_LEN

    chosen_resp = torch.randint(1, 20, (n, resp_len))
    rejected_resp = torch.randint(25, VOCAB_SIZE - 1, (n, resp_len))

    chosen_ids = torch.cat([prompts, chosen_resp], dim=1)
    rejected_ids = torch.cat([prompts, rejected_resp], dim=1)

    # response mask: prompt_len 之前=0, 之后=1
    cmask = torch.zeros(n, SEQ_LEN)
    cmask[:, PROMPT_LEN:] = 1.0
    rmask = cmask.clone()

    # KTO 非成对: 把 chosen/rejected 分开, 给 1/0 标签
    kto_ids = torch.cat([chosen_ids, rejected_ids], dim=0)  # (2n, T)
    kto_mask = torch.cat([cmask, rmask], dim=0)
    kto_labels = torch.cat([torch.ones(n), torch.zeros(n)], dim=0)  # 1=好, 0=坏
    perm = torch.randperm(2 * n)
    kto_ids, kto_mask, kto_labels = kto_ids[perm], kto_mask[perm], kto_labels[perm]

    return {
        "chosen_ids": chosen_ids,
        "chosen_resp_mask": cmask,
        "rejected_ids": rejected_ids,
        "rejected_resp_mask": rmask,
        "kto_ids": kto_ids,
        "kto_mask": kto_mask,
        "kto_labels": kto_labels,
        "resp_len": resp_len,
    }


# ============================================================
# 主函数：对比五种损失在不同 β 下的值
# ============================================================
def main():
    policy = TinyPolicy()
    ref_model = TinyPolicy()
    ref_model.load_state_dict(policy.state_dict())
    for p in ref_model.parameters():
        p.requires_grad = False

    data = build_synthetic_preference_data()

    print(f"\n📦 合成偏好数据配置:")
    print(f"  - 序列长度={SEQ_LEN}, Prompt长度={PROMPT_LEN}, Response长度={data['resp_len']}")
    print(f"  - 成对偏好对: {BATCH_SIZE} 对 (chosen/rejected)")
    print(f"  - KTO非成对: {BATCH_SIZE * 2} 条 (好:{BATCH_SIZE}, 坏:{BATCH_SIZE})")
    print(f"  - 词表大小={VOCAB_SIZE}, 隐藏维度={HIDDEN_DIM}")

    print("\n" + "-" * 72)
    print("【A】基础函数验证: get_response_logprob")
    print("-" * 72)
    with torch.no_grad():
        lp_c, tok_lp_c, len_c = get_response_logprob(
            policy, data["chosen_ids"], data["chosen_resp_mask"])
        lp_r, tok_lp_r, len_r = get_response_logprob(
            policy, data["rejected_ids"], data["rejected_resp_mask"])
        rlp_c, _, _ = get_response_logprob(
            ref_model, data["chosen_ids"], data["chosen_resp_mask"])
        rlp_r, _, _ = get_response_logprob(
            ref_model, data["rejected_ids"], data["rejected_resp_mask"])
    print(f"  初始时 π_θ = π_ref (同参数), 所以:")
    print(f"  log π_θ(chosen) 均值  = {lp_c.mean():.4f}")
    print(f"  log π_ref(chosen) 均值 = {rlp_c.mean():.4f}")
    print(f"  两者之差(初期) ≈ 0 → DPO 初始隐式奖励 ≈ 0 → loss ≈ -log σ(0) = log2 ≈ 0.693")
    print(f"  Response token 数: len_c={len_c.int().tolist()}, len_r={len_r.int().tolist()}")

    # --------------------------------------------------------------
    # 【B】各损失随 β 变化对比
    # --------------------------------------------------------------
    print("\n" + "=" * 72)
    print("【B】五损失随 β 变化对比 (前向一次, 不更新参数)")
    print("=" * 72)
    betas = [0.01, 0.05, 0.1, 0.3, 0.5, 1.0]

    print(f"\n{'β':>5s} | {'DPO_loss':>10s} {'SimPO(β=2x)':>12s} "
          f"{'IPO_loss':>10s} {'ORPO_loss':>10s} {'KTO_loss':>10s}")
    print("-" * 75)

    dpo_losses, simpo_losses, ipo_losses = [], [], []
    orpo_losses, kto_losses = [], []

    for beta in betas:
        with torch.no_grad():
            # DPO (有参考)
            dpo_l, dpo_rw, dpo_rl = dpo_loss_fn(lp_c, lp_r, rlp_c, rlp_r, beta)

            # SimPO (无参考, 习惯取 beta 为 DPO beta 的 20x 量级, 这里 2x 演示)
            simpo_l, simpo_rw, simpo_rl = simpo_loss_fn(
                lp_c, lp_r, len_c, len_r, beta=beta * 2, gamma=0.5)

            # IPO (有参考)
            ipo_l, ipo_rw, ipo_rl = ipo_loss_fn(lp_c, lp_r, rlp_c, rlp_r, beta)

            # ORPO (无参考)
            orpo_l, sft_part, or_part = orpo_loss_fn(
                policy,
                data["chosen_ids"], data["chosen_resp_mask"],
                data["rejected_ids"], data["rejected_resp_mask"],
                lam=0.5)

            # KTO (有参考, 非成对)
            kto_lp, _, _ = get_response_logprob(
                policy, data["kto_ids"], data["kto_mask"])
            kto_rlp, _, _ = get_response_logprob(
                ref_model, data["kto_ids"], data["kto_mask"])
            kto_l, kto_r, kto_z = kto_loss_fn(
                kto_lp, kto_rlp, beta, data["kto_labels"], lam=1.5)

            dpo_losses.append(dpo_l.item())
            simpo_losses.append(simpo_l.item())
            ipo_losses.append(ipo_l.item())
            orpo_losses.append(orpo_l.item())
            kto_losses.append(kto_l.item())

            print(f"{beta:5.2f} | {dpo_l.item():10.4f} {simpo_l.item():12.4f} "
                  f"{ipo_l.item():10.4f} {orpo_l.item():10.4f} {kto_l.item():10.4f}")

    # 趋势说明
    print("\n📈 β 对各损失的影响解读:")
    print("  · DPO: β↑ → 隐式奖励尺度↑ → sigmoid(logit)更陡 → loss变化 (理论上初期β=0.1最佳)")
    print("  · SimPO: 无参考, 长度归一除|y|抑制长回答偏好, +γ margin强制显著差异")
    print("  · IPO: 目标是逼近 1/(2β) 而非无限大, 抗过拟合能力更强")
    print("  · ORPO: 含 SFT 项 (≈常数) + Odds Ratio 项, 单阶段两得")
    print("  · KTO: 用 z_ref 作锚点, 损失厌恶 λ 让坏样本惩罚重于好样本奖励")

    # --------------------------------------------------------------
    # 【C】参考模型的作用演示
    # --------------------------------------------------------------
    print("\n" + "=" * 72)
    print("【C】参考模型 π_ref 的作用: 训练几步后对比 有/无参考 的隐式奖励")
    print("=" * 72)

    # 训练策略几步 (用 DPO loss, beta=0.1)
    opt = torch.optim.AdamW(policy.parameters(), lr=5e-3)
    BETA_TRAIN = 0.1
    train_hist = {"step": [], "dpo_loss": [], "margin": [], "acc": [],
                  "kl_chosen": [], "kl_rejected": []}

    for step in range(6):
        policy.train()
        lp_c, _, _ = get_response_logprob(policy, data["chosen_ids"], data["chosen_resp_mask"])
        lp_r, _, _ = get_response_logprob(policy, data["rejected_ids"], data["rejected_resp_mask"])
        with torch.no_grad():
            rlp_c, _, _ = get_response_logprob(ref_model, data["chosen_ids"], data["chosen_resp_mask"])
            rlp_r, _, _ = get_response_logprob(ref_model, data["rejected_ids"], data["rejected_resp_mask"])

        dpo_l, dpo_rw, dpo_rl = dpo_loss_fn(lp_c, lp_r, rlp_c, rlp_r, BETA_TRAIN)

        opt.zero_grad()
        dpo_l.backward()
        opt.step()

        with torch.no_grad():
            margin = (dpo_rw - dpo_rl).mean().item()
            acc = (dpo_rw > dpo_rl).float().mean().item()
            kl_c = (lp_c - rlp_c).mean().item()
            kl_r = (lp_r - rlp_r).mean().item()

        train_hist["step"].append(step)
        train_hist["dpo_loss"].append(dpo_l.item())
        train_hist["margin"].append(margin)
        train_hist["acc"].append(acc)
        train_hist["kl_chosen"].append(kl_c)
        train_hist["kl_rejected"].append(kl_r)

        print(f"  Step {step:2d} | DPO loss={dpo_l.item():.4f} "
              f"| 奖励margin(r_w-r_l)={margin:+.4f} | 偏好准确率={acc:.2f}")
        print(f"         | KL(chosen, ref)={kl_c:+.4f} "
              f"| KL(rejected, ref)={kl_r:+.4f} "
              f"(好样本KL略升/坏样本KL略降 → 相对ref偏移体现偏好)")

    print(f"\n📊 训练6步后 DPO 指标变化:")
    print(f"  loss:   {train_hist['dpo_loss'][0]:.4f} → {train_hist['dpo_loss'][-1]:.4f} (↓)")
    print(f"  margin: {train_hist['margin'][0]:+.4f} → {train_hist['margin'][-1]:+.4f} (↑)")
    print(f"  acc:    {train_hist['acc'][0]:.2f} → {train_hist['acc'][-1]:.2f} (↑)")

    # --------------------------------------------------------------
    # 【D】SimPO / ORPO 单独训练演示 (无参考模型)
    # --------------------------------------------------------------
    print("\n" + "=" * 72)
    print("【D】Reference-free 方案: SimPO (长度归一+margin) & ORPO (SFT+偏好融合)")
    print("=" * 72)

    policy2 = TinyPolicy()
    opt2 = torch.optim.AdamW(policy2.parameters(), lr=5e-3)
    print("\n  --- SimPO 训练 (无ref, β=2.0, γ=0.5, 长度归一 1/|y|) ---")
    for step in range(4):
        lp_c2, _, lc2 = get_response_logprob(policy2, data["chosen_ids"], data["chosen_resp_mask"])
        lp_r2, _, lr2 = get_response_logprob(policy2, data["rejected_ids"], data["rejected_resp_mask"])
        sl, srw, srl = simpo_loss_fn(lp_c2, lp_r2, lc2, lr2, beta=2.0, gamma=0.5)
        opt2.zero_grad()
        sl.backward()
        opt2.step()
        with torch.no_grad():
            margin_s = (srw - srl).mean().item()
            acc_s = (srw > srl).float().mean().item()
        print(f"    Step {step} | SimPO loss={sl.item():.4f} | margin={margin_s:+.4f} | acc={acc_s:.2f}")

    policy3 = TinyPolicy()
    opt3 = torch.optim.AdamW(policy3.parameters(), lr=5e-3)
    print("\n  --- ORPO 训练 (无ref, SFT + OddsRatio, λ=0.5) ---")
    for step in range(4):
        orl, sft_p, or_p = orpo_loss_fn(
            policy3,
            data["chosen_ids"], data["chosen_resp_mask"],
            data["rejected_ids"], data["rejected_resp_mask"],
            lam=0.5)
        opt3.zero_grad()
        orl.backward()
        opt3.step()
        print(f"    Step {step} | ORPO loss={orl.item():.4f} "
              f"(SFT项={sft_p:.3f} + 0.5·OR项={or_p:.3f})")

    # --------------------------------------------------------------
    # 【E】各变体对比总结
    # --------------------------------------------------------------
    print("\n" + "=" * 72)
    print("【E】五种直接对齐变体对比总结")
    print("=" * 72)
    print(f"{'方法':<6s} {'数据形式':<10s} {'参考模型':<8s} {'损失形式':<24s} {'核心优势'}")
    print("-" * 72)
    print(f"DPO    {'成对':<10s} {'需要':<8s} {'-logsigmoid(βΔlog ratio)':<24s} 理论清晰, 等价RLHF")
    print(f"SimPO  {'成对':<10s} {'无需':<8s} {'长度归一+margin':<24s}   省显存, 抑制长度偏置")
    print(f"KTO    {'非成对':<10s} {'需要':<8s} {'前景理论+损失厌恶λ':<24s} 数据易采集(👍/👎)")
    print(f"IPO    {'成对':<10s} {'需要':<8s} {'(Δr-1/2β)² 等周约束':<24s} 抗过拟合, 不无限放大")
    print(f"ORPO   {'成对':<10s} {'无需':<8s} {'SFT + λ·OddsRatio':<24s}  单阶段, 不遗忘能力")

    print("\n🔑 工程要点:")
    print("  · DPO β ∈ [0.1, 0.5]: β小→激进易崩, β大→保守对齐弱")
    print("  · 必须严格只在 response 部分算 logprob (prompt 部分 mask)")
    print("  · 初始 π_θ=π_ref → loss = -logσ(0) = log2 ≈ 0.693 (正常)")
    print("  · 可加 α·L_SFT(y_w) 防 DPO 遗忘 SFT 能力 (ORPO 内置)")
    print("  · SimPO γ 典型 0.5~1.0, ORPO λ 典型 0.1~1.0")
    print("\n🎉 DPO 与直接对齐五损失对比演示完成!")


if __name__ == "__main__":
    main()
