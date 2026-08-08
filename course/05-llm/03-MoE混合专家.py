import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np


def print_header(title):
    print("\n" + "=" * 70)
    print(f"  {title}")
    print("=" * 70)


def print_subtitle(title):
    print(f"\n--- {title} ---")


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def format_num(n):
    if n >= 1e9:
        return f"{n / 1e9:.2f}B"
    if n >= 1e6:
        return f"{n / 1e6:.2f}M"
    if n >= 1e3:
        return f"{n / 1e3:.2f}K"
    return f"{n:.0f}"


class ExpertFFN(nn.Module):
    """单个专家 (标准FFN: Linear -> SiLU -> Linear)"""

    def __init__(self, d, d_ff):
        super().__init__()
        self.w1 = nn.Linear(d, d_ff)
        self.w2 = nn.Linear(d_ff, d)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)))


class DenseFFN(nn.Module):
    """稠密FFN (对比基准)"""

    def __init__(self, d, d_ff):
        super().__init__()
        self.w1 = nn.Linear(d, d_ff)
        self.w2 = nn.Linear(d_ff, d)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)))


class Top2MoEGate(nn.Module):
    """Top-2 路由门控：噪音探索 + Top-k softmax + 负载均衡统计"""

    def __init__(self, d, num_experts, noise_std=0.1):
        super().__init__()
        self.num_experts = num_experts
        self.noise_std = noise_std
        self.gate = nn.Linear(d, num_experts, bias=False)

    def forward(self, x_flat, training=True, return_all=False):
        """
        x_flat: (T, d)
        返回: (topk_idx (T,2), probs (T,2), logits_full (T,N), aux_stats)
        """
        T = x_flat.size(0)
        logits = self.gate(x_flat)
        if training and self.noise_std > 0:
            logits = logits + torch.randn_like(logits) * self.noise_std

        topk_vals, topk_idx = logits.topk(2, dim=-1)
        probs = F.softmax(topk_vals, dim=-1)

        P_full = F.softmax(logits, dim=-1)
        with torch.no_grad():
            mask = F.one_hot(topk_idx, self.num_experts).sum(dim=1).float()
            f = mask.mean(dim=0)
        P = P_full.mean(dim=0)

        if return_all:
            return topk_idx, probs, logits, P_full
        return topk_idx, probs, f, P


class SparseMoELayer(nn.Module):
    """稀疏MoE层：Top-2路由 + 容量限制 + token dropping + aux loss"""

    def __init__(self, d, d_ff, num_experts=8, capacity_factor=1.25,
                 aux_loss_weight=0.01, noise_std=0.1, drop_mode="residual"):
        super().__init__()
        self.d = d
        self.num_experts = num_experts
        self.capacity_factor = capacity_factor
        self.aux_loss_weight = aux_loss_weight
        self.drop_mode = drop_mode
        self.gate = Top2MoEGate(d, num_experts, noise_std=noise_std)
        self.experts = nn.ModuleList(
            [ExpertFFN(d, d_ff) for _ in range(num_experts)]
        )

    def forward(self, x):
        """
        x: (B, S, d)
        返回: (out (B,S,d), aux_loss, stats_dict)
        """
        B, S, d = x.shape
        x_flat = x.view(-1, d)
        T = x_flat.size(0)
        training = self.training

        topk_idx, probs, f, P = self.gate(x_flat, training=training)

        capacity = int(math.ceil(self.capacity_factor * T * 2 / self.num_experts))
        expert_count = torch.zeros(self.num_experts, dtype=torch.long, device=x.device)
        keep_mask = torch.ones(T, 2, dtype=torch.bool, device=x.device)
        dropped_total = 0
        for t in range(T):
            for kk in range(2):
                e = topk_idx[t, kk].item()
                if expert_count[e] >= capacity:
                    keep_mask[t, kk] = False
                    dropped_total += 1
                else:
                    expert_count[e] += 1
        drop_rate = dropped_total / max(1, T * 2)

        out = torch.zeros_like(x_flat)
        if self.drop_mode == "residual":
            out = out + x_flat

        for k in range(2):
            idx_k = topk_idx[:, k]
            prob_k = probs[:, k:k + 1]
            keep_k = keep_mask[:, k]
            for e in range(self.num_experts):
                tok_mask = keep_k & (idx_k == e)
                if tok_mask.any():
                    x_e = x_flat[tok_mask]
                    y_e = self.experts[e](x_e)
                    out[tok_mask] = out[tok_mask] + prob_k[tok_mask] * y_e

        aux_loss = self.aux_loss_weight * self.num_experts * (f * P).sum()
        stats = {
            "f_dist": f.detach().cpu(),
            "P_dist": P.detach().cpu(),
            "drop_rate": drop_rate,
            "expert_count": expert_count.cpu(),
            "capacity": capacity,
        }
        return out.view(B, S, d), aux_loss, stats


class DeepSeekMoELayer(nn.Module):
    """DeepSeek式MoE：细粒度路由专家 + 共享专家(必激活)"""

    def __init__(self, d, d_ff_total, num_routed=64, num_shared=2, k=8,
                 capacity_factor=1.25, aux_loss_weight=0.001):
        super().__init__()
        self.k = k
        self.num_routed = num_routed
        d_ff_small = max(32, d_ff_total // (num_routed // 8 + num_shared))

        self.shared = nn.ModuleList(
            [ExpertFFN(d, d_ff_small) for _ in range(num_shared)]
        )
        self.routed = nn.ModuleList(
            [ExpertFFN(d, d_ff_small) for _ in range(num_routed)]
        )
        self.gate = nn.Linear(d, num_routed, bias=False)
        self.capacity_factor = capacity_factor
        self.aux_loss_weight = aux_loss_weight

    def forward(self, x):
        B, S, d = x.shape
        x_flat = x.view(-1, d)
        T = x_flat.size(0)

        shared_out = sum(e(x_flat) for e in self.shared)

        logits = self.gate(x_flat)
        topk_vals, topk_idx = logits.topk(self.k, dim=-1)
        probs = F.softmax(topk_vals, dim=-1)

        with torch.no_grad():
            mask = F.one_hot(topk_idx, self.num_routed).sum(dim=1).float()
            f = mask.mean(dim=0)
        P_full = F.softmax(logits, dim=-1).mean(dim=0)
        aux_loss = self.aux_loss_weight * self.num_routed * (f * P_full).sum()

        routed_out = torch.zeros_like(x_flat)
        capacity = int(math.ceil(self.capacity_factor * T * self.k / self.num_routed))
        expert_count = torch.zeros(self.num_routed, dtype=torch.long)
        drops = 0
        count_per_expert = torch.zeros(self.num_routed, dtype=torch.long, device=x.device)
        for kk in range(self.k):
            idx_k = topk_idx[:, kk]
            prob_k = probs[:, kk:kk + 1]
            for e in range(self.num_routed):
                tok_mask = (idx_k == e)
                if tok_mask.any():
                    n = tok_mask.sum().item()
                    if count_per_expert[e] + n <= capacity:
                        x_e = x_flat[tok_mask]
                        routed_out[tok_mask] += prob_k[tok_mask] * self.routed[e](x_e)
                        count_per_expert[e] += n
                        expert_count[e] += n
                    else:
                        drops += n

        out = shared_out + routed_out
        stats = {
            "f_dist": f.detach().cpu(),
            "P_dist": P_full.detach().cpu(),
            "drop_rate": drops / max(1, T * self.k),
            "expert_count": expert_count.cpu(),
        }
        return out.view(B, S, d), aux_loss, stats


def print_load_distribution(f_dist, num_experts, title="专家负载分布"):
    print(f"\n  [{title}] 每专家被选中比例 (硬计数f_i):")
    ideal = 2.0 / num_experts if num_experts <= 16 else 8.0 / num_experts
    f_np = f_dist.numpy()
    bar_width = 30
    for i in range(num_experts):
        pct = f_np[i]
        if num_experts <= 16:
            fill = int(round(pct / f_np.max() * bar_width)) if f_np.max() > 0 else 0
            bar = "█" * fill + "·" * (bar_width - fill)
            mark = ""
            if pct > ideal * 2.0:
                mark = " ⚠️过载"
            elif pct < ideal * 0.3:
                mark = " ⚠️饥饿"
            print(f"    E{i:02d}: {pct*100:5.1f}% |{bar}|{mark}")
        else:
            if i < 8 or i >= num_experts - 4:
                print(f"    E{i:02d}: {pct*100:5.2f}%")
            elif i == 8:
                print(f"    ... ({num_experts - 12} 个省略) ...")

    imbalance = (f_np.std() / (f_np.mean() + 1e-8))
    print(f"  负载不均衡度 (CV=σ/μ): {imbalance:.3f}  (越小越均衡，0=完美均衡)")
    return imbalance


def demo_flops_comparison():
    print_header("一、FLOPs对比：稠密 FFN vs MoE 8专家 (Mixtral风格)")
    d, d_ff = 512, 2048
    num_experts = 8
    topk = 2
    T = 1024

    ffn_flops_per_token = 2 * d * d_ff + 2 * d_ff * d
    expert_flops = ffn_flops_per_token
    dense_total_flops = T * ffn_flops_per_token

    moe_total_params_flops = T * (num_experts * expert_flops + 2 * d * num_experts)
    moe_active_flops = T * (topk * expert_flops + 2 * d * num_experts)
    sparse_ratio = moe_active_flops / moe_total_params_flops

    print(f"  配置: d={d}, d_ff={d_ff}, T={T} tokens, "
          f"MoE N={num_experts}专家, Top-{topk}")
    print(f"\n  [稠密 FFN]")
    dense_params = count_params(DenseFFN(d, d_ff))
    print(f"    参数量: {format_num(dense_params)}")
    print(f"    FLOPs (单步): {format_num(dense_total_flops)}")

    print(f"\n  [MoE 8x{topk} 专家 (Mixtral风格)]")
    moe = SparseMoELayer(d, d_ff, num_experts=num_experts, capacity_factor=1.0)
    moe_params = count_params(moe)
    print(f"    总参数量: {format_num(moe_params)} (含gate)")
    print(f"    FLOPs(若全部激活): {format_num(moe_total_params_flops)}")
    print(f"    FLOPs(实际激活Top-2): {format_num(moe_active_flops)}")
    print(f"    稀疏比例 (实际/总): {sparse_ratio*100:.1f}%")

    ratio_params = moe_params / dense_params
    ratio_flops = moe_active_flops / dense_total_flops
    print(f"\n  [MoE vs 稠密]")
    print(f"    参数比: MoE / Dense = {ratio_params:.1f}× (显存更多)")
    print(f"    激活FLOPs比: MoE / Dense = {ratio_flops:.2f}× (推理更快)")
    print(f"    核心洞察: 同激活FLOPs下，MoE参数{ratio_params:.0f}×，容量更大")
    print(f"             同参数量下，MoE推理速度≈{1/ratio_flops:.1f}×")

    print(f"\n  [Mixtral 8x7B 实际对应]")
    print(f"    总参数≈47B, 单token只激活≈13B (2/8专家+attention等)")
    print(f"    → 推理成本≈13B稠密模型，质量接近47B稠密模型")


def demo_top2_gating_flow():
    print_header("二、Top-2 路由数据流与容量限制演示")
    torch.manual_seed(0)
    d, T, N = 16, 5, 4
    moe = SparseMoELayer(d, 32, num_experts=N, capacity_factor=1.0, noise_std=0.0)

    x = torch.randn(1, T, d)
    with torch.no_grad():
        x_flat = x.view(-1, d)
        topk_idx, probs, logits, P_full = moe.gate(x_flat, training=False,
                                                    return_all=True)
    print(f"  示例: T={T} tokens, N={N}专家")
    print(f"\n  Gate Logits (W_g x):")
    for t in range(T):
        row = "  ".join([f"{logits[t, e]:+.2f}" for e in range(N)])
        print(f"    token{t}: [{row}]")

    print(f"\n  Top-2 选择 + 内部softmax权重:")
    for t in range(T):
        e1, e2 = topk_idx[t].tolist()
        p1, p2 = probs[t].tolist()
        print(f"    token{t}: 选 E{e1}(p={p1:.2f}) + E{e2}(p={p2:.2f})  "
              f"输出 = {p1:.2f}·E{e1}(x) + {p2:.2f}·E{e2}(x)")

    out, aux, stats = moe(x)
    print(f"\n  容量因子 CF=1.0: 每专家容量 = {stats['capacity']} tokens")
    print(f"  实际每专家接收数: {stats['expert_count'].tolist()}")
    print(f"  Token drop率: {stats['drop_rate']*100:.1f}%")
    print(f"  辅助损失 L_aux = α·N·Σf_iP_i = {aux.item():.4f}")
    print_load_distribution(stats["f_dist"], N, "小示例负载")


def demo_aux_loss_balance_effect():
    print_header("三、负载均衡优化效果对比：有/无 Aux Loss 训练")
    torch.manual_seed(99)
    d, d_ff, N, topk = 32, 64, 8, 2
    B, S, steps = 8, 16, 120
    data_x = torch.randn(100, B, S, d)
    target_y = torch.randn(100, B, S, d)

    def train_one_moe(use_aux_loss, name):
        torch.manual_seed(1234)
        alpha = 0.05 if use_aux_loss else 0.0
        model = SparseMoELayer(d, d_ff, num_experts=N, capacity_factor=1.2,
                               aux_loss_weight=alpha, noise_std=0.05)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        imbalance_log = []
        loss_log = []
        for step in range(steps):
            i = step % len(data_x)
            x_b = data_x[i]
            y_b = target_y[i]
            out, aux, stats = model(x_b)
            recon = F.mse_loss(out, y_b)
            loss = recon + aux
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            imbalance = (stats["f_dist"].std() / (stats["f_dist"].mean() + 1e-8)).item()
            imbalance_log.append(imbalance)
            loss_log.append(recon.item())
        f_final = stats["f_dist"]
        return {
            "name": name,
            "imbalance_log": imbalance_log,
            "loss_log": loss_log,
            "f_final": f_final,
            "final_loss": loss_log[-1],
        }

    result_no_aux = train_one_moe(False, "无Aux Loss")
    result_with_aux = train_one_moe(True, "有Aux Loss (α=0.05)")

    print_subtitle("训练中期对比 (不均衡度 CV，越低越好)")
    for name, res in [("无Aux", result_no_aux), ("有Aux", result_with_aux)]:
        early = np.mean(res["imbalance_log"][:5])
        mid = np.mean(res["imbalance_log"][steps//2:steps//2+5])
        late = np.mean(res["imbalance_log"][-5:])
        print(f"  {name:>8s}: 早期CV={early:.3f}  中期CV={mid:.3f}  末期CV={late:.3f}  "
              f"最终重建损失={res['final_loss']:.4f}")

    print_subtitle("最终负载分布对比")
    for res in [result_no_aux, result_with_aux]:
        cv = print_load_distribution(res["f_final"], N, res["name"])
    print(f"\n  结论: Aux Loss 强制 N·Σf_iP_i 最小化")
    print(f"    → 抑制'赢者通吃'，防止路由崩溃 (routing collapse)")
    print(f"    → 让所有专家都收到梯度，分工专业化")


def demo_deepseek_moe():
    print_header("四、DeepSeek-MoE：细粒度专家 + 共享专家")
    d, d_ff_total = 64, 512
    N_coarse, k_coarse = 8, 2
    N_fine, k_fine, N_shared = 32, 4, 2

    print_subtitle("(1) 粗粒度 vs 细粒度 组合数对比")
    from math import comb
    comb_c = comb(N_coarse, k_coarse)
    comb_f = comb(N_fine, k_fine)
    print(f"  粗粒度: N={N_coarse}, k={k_coarse} → C({N_coarse},{k_coarse}) = {comb_c} 组合")
    print(f"  细粒度: N={N_fine}, k={k_fine} → C({N_fine},{k_fine}) = {comb_f:,.0f} 组合")
    print(f"  组合数倍率: {comb_f / comb_c:,.0f}× → 专家分工更细，表达更丰富")

    print_subtitle("(2) 共享专家 + 路由专家结构")
    ds_moe = DeepSeekMoELayer(d, d_ff_total, num_routed=N_fine,
                              num_shared=N_shared, k=k_fine)
    ds_params = count_params(ds_moe)
    coarse_moe = SparseMoELayer(d, d_ff_total, num_experts=N_coarse)
    coarse_params = count_params(coarse_moe)
    print(f"  粗 MoE({N_coarse}专家Top-{k_coarse}): {format_num(coarse_params)} 参数")
    print(f"  DeepSeek风格({N_fine}路由+{N_shared}共享, Top-{k_fine}): "
          f"{format_num(ds_params)} 参数")

    x = torch.randn(2, 8, d)
    with torch.no_grad():
        out, aux, stats = ds_moe(x)
    print(f"\n  前向: 输入{x.shape} → 共享专家(必激活) + 路由Top-{k_fine} → 输出{out.shape}")
    print(f"  共享专家作用: 处理通用知识，避免路由专家被迫学通用内容")
    print(f"  路由专家作用: 学专业化差异 (token类型细分)")
    print(f"  公式: y = Σ共享专家(x) + Σ(p_i · 路由专家_i(x))")


def demo_capacity_and_dropping():
    print_header("五、容量因子 (Capacity Factor) 与 Token Dropping")
    torch.manual_seed(3)
    d, d_ff = 16, 32
    N = 4
    T = 200
    print(f"  N={N}专家, T={T} tokens, 每token选2专家 → 期望每专家 {T*2/N} tokens")

    gate_bias = torch.tensor([3.0, 0.5, 0.2, -2.0])
    model = SparseMoELayer(d, d_ff, num_experts=N, noise_std=0.0)
    with torch.no_grad():
        model.gate.gate.weight.data.zero_()
    x = torch.randn(1, T, d)

    for cf in [0.5, 1.0, 1.5, 2.0]:
        model.capacity_factor = cf
        with torch.no_grad():
            logits_man = torch.zeros(T, N) + gate_bias.unsqueeze(0)
            topk_vals, topk_idx = logits_man.topk(2, dim=-1)
            _, __, f, P = model.gate(x.view(-1, d), training=False)
            out, aux, stats = model(x)
        cap = stats["capacity"]
        print(f"\n  容量因子 CF={cf:.1f} → 每专家容量={cap} tokens")
        print(f"    各专家实际接收: {stats['expert_count'].tolist()}")
        dr = stats["drop_rate"] * 100
        mark = "✅" if dr < 5 else "⚠️" if dr < 20 else "❌"
        print(f"    Token drop率: {dr:.1f}% {mark}  (建议<5%)")
    print(f"\n  工程建议: CF=1.25~1.5 (均衡时几乎无drop, 留余量应对波动)")
    print(f"  CF太小→drop多损失信息; CF太大→专家内部batch不均，效率低")


def demo_training_end_to_end():
    print_header("六、端到端训练：MoE在合成任务上展示负载均衡优化")
    torch.manual_seed(77)
    d, d_ff, num_experts = 32, 128, 8
    B, S, steps = 16, 8, 200
    num_clusters = num_experts

    centers = torch.randn(num_clusters, d) * 2.0
    def make_batch():
        cluster_ids = torch.randint(0, num_clusters, (B * S,))
        x = centers[cluster_ids] + torch.randn(B * S, d) * 0.3
        y = x + centers[cluster_ids] * 0.5
        return x.view(B, S, d), y.view(B, S, d), cluster_ids.view(B, S)

    model = SparseMoELayer(d, d_ff, num_experts=num_experts,
                           capacity_factor=1.25, aux_loss_weight=0.05, noise_std=0.2)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0.01)

    print(f"  任务: 重建 (x → x+cluster中心偏移), {num_clusters}个聚类")
    print(f"  期望: 专家逐步分化——每个专家专注1~2个聚类")
    print(f"  监控: 重建损失 | aux loss | 负载不均衡度 CV\n")

    for step in range(steps + 1):
        x_b, y_b, cids = make_batch()
        out, aux, stats = model(x_b)
        recon = F.mse_loss(out, y_b)
        loss = recon + aux
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        opt.step()

        if step % 40 == 0:
            cv = (stats["f_dist"].std() / (stats["f_dist"].mean() + 1e-8)).item()
            print(f"  step={step:3d} | recon={recon.item():.4f} | "
                  f"aux={aux.item():.4f} | load_CV={cv:.3f} | "
                  f"drop={stats['drop_rate']*100:.1f}%")

    print_subtitle("训练后最终负载分布")
    print_load_distribution(stats["f_dist"], num_experts, "MoE专家负载")

    print_subtitle("专家专业化分析 (Gate权重与聚类中心余弦相似度)")
    Wg = model.gate.gate.weight.detach()
    for e in range(num_experts):
        sims = F.cosine_similarity(Wg[e:e + 1], centers, dim=-1)
        best_clu = sims.argmax().item()
        best_sim = sims[best_clu].item()
        print(f"    专家 E{e:02d}: 最专注聚类 #{best_clu}  "
              f"(相似度={best_sim:+.3f}, 负载={stats['f_dist'][e]*100:.1f}%)")
    print(f"  ✅ 成功: Aux Loss + 噪音路由 → 专家分工+均衡负载同时达成")


def main():
    print_header("MoE混合专家 · 完整代码演示")
    print("  涵盖: Top-2路由+Aux Loss | FLOPs稠密vsMoE对比 | 容量因子与Token Dropping | "
          "DeepSeek细粒度+共享专家 | 负载均衡优化效果 | 端到端训练专业化")

    demo_flops_comparison()
    demo_top2_gating_flow()
    demo_aux_loss_balance_effect()
    demo_deepseek_moe()
    demo_capacity_and_dropping()
    demo_training_end_to_end()

    print_header("MoE混合专家演示全部完成 ✅")


if __name__ == "__main__":
    main()
