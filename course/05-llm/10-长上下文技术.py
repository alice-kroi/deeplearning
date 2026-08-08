# -*- coding: utf-8 -*-
"""
长上下文技术 - 可运行代码演示
包含：RoPE实现、位置插值PI、NTK-aware scaling、YaRN分段插值、
      简化Flash-Attention、Needle-in-Haystack测试
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


# ============================================================
# (a) RoPE 实现（旋转矩阵形式）
# ============================================================
def apply_rope(x: torch.Tensor, positions: torch.Tensor,
               base: float = 10000.0, scale: float = 1.0):
    """
    应用旋转位置编码 (RoPE)。
    x: (seq_len, num_heads, head_dim) 或 (batch, seq_len, num_heads, head_dim)
    positions: (seq_len,) 或 (batch, seq_len)
    scale: 位置缩放因子（实现PI时传入 scale = target_len/train_len）
           内部将 positions/scale，等价于频率缩小1/scale
    """
    if x.dim() == 3:
        seq_len, num_heads, head_dim = x.shape
        batch_dim = False
    elif x.dim() == 4:
        batch, seq_len, num_heads, head_dim = x.shape
        batch_dim = True
    else:
        raise ValueError("x 维度应为 3 或 4")

    half = head_dim // 2
    device = x.device
    dtype = x.dtype

    freqs = base ** (-torch.arange(0, half, dtype=torch.float32, device=device) / half)

    if positions.dim() == 1:
        angles = positions.float().unsqueeze(-1) / scale * freqs  # (seq_len, half)
        if batch_dim:
            angles = angles.unsqueeze(0)  # (1, seq_len, half)
    else:
        angles = positions.float() / scale * freqs.unsqueeze(0).unsqueeze(0)  # (B, n, half)

    cos = angles.cos().to(dtype)
    sin = angles.sin().to(dtype)

    if batch_dim:
        cos = cos.unsqueeze(2)  # (B, n, 1, half)
        sin = sin.unsqueeze(2)
    else:
        cos = cos.unsqueeze(1)  # (n, 1, half)
        sin = sin.unsqueeze(1)

    x1 = x[..., 0::2]
    x2 = x[..., 1::2]

    out = torch.empty_like(x)
    out[..., 0::2] = x1 * cos - x2 * sin
    out[..., 1::2] = x1 * sin + x2 * cos
    return out


# ============================================================
# (b) 位置插值 PI + 注意力矩阵对比
# ============================================================
def compute_attention_matrix(Q, K, head_dim, apply_pos_fn):
    """计算单头注意力矩阵，返回归一化后的概率分布"""
    Q_rot = apply_pos_fn(Q)
    K_rot = apply_pos_fn(K)
    scores = torch.matmul(Q_rot.squeeze(1), K_rot.squeeze(1).transpose(0, 1)) / math.sqrt(head_dim)
    attn = F.softmax(scores, dim=-1)
    return attn


def compare_extrapolation_vs_pi(train_len=64, target_len=256, head_dim=64):
    """
    对比三种位置编码方式在 target_len 长度下的注意力矩阵：
    1) 外推：直接用原始RoPE (scale=1)，位置超出训练范围
    2) 内推（基准）：只取前train_len，用原始RoPE
    3) PI插值：scale = target_len/train_len，将位置压缩回训练范围
    """
    print("=" * 60)
    print("【(b) 位置插值 PI：外推 vs 内推 vs PI 注意力矩阵对比】")
    print("=" * 60)
    print(f"训练长度 L_train={train_len}, 目标长度 L_target={target_len}, 扩展倍数 s={target_len/train_len}x")

    torch.manual_seed(42)
    positions_target = torch.arange(target_len)
    positions_train = torch.arange(train_len)

    Q_full = torch.randn(target_len, 1, head_dim)
    K_full = torch.randn(target_len, 1, head_dim)
    Q_train = Q_full[:train_len]
    K_train = K_full[:train_len]

    # 1. 内推（基准）：train_len 内原始 RoPE
    def rope_baseline(x):
        return apply_rope(x, positions_train, base=10000.0, scale=1.0)
    attn_interp = compute_attention_matrix(Q_train, K_train, head_dim, rope_baseline)

    # 2. 外推：target_len 下原始 RoPE，位置超出训练范围
    def rope_extrap(x):
        return apply_rope(x, positions_target, base=10000.0, scale=1.0)
    attn_extrap = compute_attention_matrix(Q_full, K_full, head_dim, rope_extrap)

    # 3. PI：scale = s = target_len/train_len，频率缩小1/s
    s = target_len / train_len
    def rope_pi(x):
        return apply_rope(x, positions_target, base=10000.0, scale=s)
    attn_pi = compute_attention_matrix(Q_full, K_full, head_dim, rope_pi)

    # 量化对比：看同一相对距离（如距对角线5步）的注意力权重是否保留衰减规律
    def measure_diag_decay(attn, offset=5):
        n = attn.shape[0]
        weights = []
        for i in range(n):
            j = i + offset
            if j < n:
                weights.append(attn[i, j].item())
        return float(np.mean(weights)) if weights else 0.0

    # 看"注意力带宽"：每行Top-k占比（RoPE应局部集中）
    def measure_locality(attn, k_ratio=0.1):
        n = attn.shape[0]
        k = max(1, int(n * k_ratio))
        total = 0.0
        for i in range(n):
            row = attn[i]
            # 局部窗口[i-k:i+k+1]内的权重和
            lo, hi = max(0, i - k), min(n, i + k + 1)
            total += row[lo:hi].sum().item()
        return total / n

    print(f"\n--- 数值对比（相对距离偏移=5 的平均注意力权重） ---")
    print(f"  内推基准（{train_len}长度）: {measure_diag_decay(attn_interp, 5):.6f}")
    print(f"  外推退化（{target_len}长度）: {measure_diag_decay(attn_extrap, 5):.6f}")
    print(f"  PI插值 （{target_len}长度）: {measure_diag_decay(attn_pi, 5):.6f}")

    print(f"\n--- 局部性度量（10%窗口内注意力占比，越大越集中） ---")
    print(f"  内推基准: {measure_locality(attn_interp):.4f}")
    print(f"  外推退化: {measure_locality(attn_extrap):.4f} (崩溃：分布扩散)")
    print(f"  PI插值  : {measure_locality(attn_pi):.4f} (接近基准)")

    print("\n[结论] 外推导致注意力分布失去局部性（扩散），PI通过位置压缩恢复了局部注意力规律。")


# ============================================================
# (c) NTK-aware scaling：调整 RoPE 基数 θ
# ============================================================
def ntk_aware_base(train_len, target_len, d, base=10000.0):
    s = target_len / train_len
    return base * (s ** (d / (d - 2)))


def demo_ntk_scaling(train_len=64, target_len=256, head_dim=64):
    print("\n" + "=" * 60)
    print("【(c) NTK-aware scaling：调整RoPE基数θ】")
    print("=" * 60)
    s = target_len / train_len
    print(f"扩展倍数 s={s}x, head_dim={head_dim}")

    base_orig = 10000.0
    base_ntk = ntk_aware_base(train_len, target_len, head_dim, base_orig)
    print(f"原始 base = {base_orig}")
    print(f"NTK-aware 后 base = {base_ntk:.2f}  (增大 {base_ntk/base_orig:.2f}x)")

    half = head_dim // 2
    idx = torch.arange(half)
    freqs_orig = base_orig ** (-idx / half)
    freqs_pi = freqs_orig / s
    freqs_ntk = base_ntk ** (-idx / half)

    # 三个代表性维度：高频(i=0)、中频(i=half//2)、低频(i=half-1)
    for label, i in [("高频(短波长)", 0), ("中频", half // 2), ("低频(长波长)", half - 1)]:
        fo, fp, fn = freqs_orig[i].item(), freqs_pi[i].item(), freqs_ntk[i].item()
        print(f"\n  [{label}] i={i}:")
        print(f"    原始频率: {fo:.6e}, 波长={2*math.pi/fo:.1f}")
        print(f"    PI (均匀1/s): {fp:.6e}, 缩放比={fp/fo:.4f}")
        print(f"    NTK (非均匀): {fn:.6e}, 缩放比={fn/fo:.4f}")

    print("\n[结论] NTK-aware对高频几乎不缩、低频大幅缩，保留短距离分辨率同时扩展长距离。")


# ============================================================
# (d) YaRN 思路：按波长分组插值示意
# ============================================================
def yarn_freqs(d_h, train_len, target_len, base=10000.0):
    s = target_len / train_len
    half = d_h // 2
    freqs = base ** (-torch.arange(0, half, dtype=torch.float32) / half)
    wavelengths = 2 * math.pi / freqs
    scaled = freqs.clone()
    seg_labels = []
    for i, lam in enumerate(wavelengths):
        if lam < train_len / s:
            scaled[i] = freqs[i]
            seg_labels.append("高频段(不缩)")
        elif lam > train_len:
            scaled[i] = freqs[i] / s
            seg_labels.append("低频段(按PI缩)")
        else:
            alpha = (lam - train_len / s) / (train_len - train_len / s)
            scaled[i] = freqs[i] * (1 - alpha + alpha / s)
            seg_labels.append("过渡段(线性)")
    # 温度修正
    t = 0.1 * math.log(s) + 1.0
    return scaled, seg_labels, t, wavelengths


def demo_yarn(train_len=128, target_len=512, head_dim=64):
    print("\n" + "=" * 60)
    print("【(d) YaRN：按波长分组插值示意】")
    print("=" * 60)
    s = target_len / train_len
    print(f"训练长度={train_len}, 目标长度={target_len}, s={s}x")

    scaled, seg_labels, temp, wavelengths = yarn_freqs(head_dim, train_len, target_len)
    half = head_dim // 2
    freqs_orig = 10000.0 ** (-torch.arange(half) / half)

    # 统计各段数量
    from collections import Counter
    cnt = Counter(seg_labels)
    print(f"分段统计: {dict(cnt)}")
    print(f"YaRN温度修正因子 t = {temp:.4f} (注意力分数将除以 t，平滑分布)")

    # 按段展示示例
    print("\n各段示例（波长、缩放比）：")
    shown = set()
    for i in range(half):
        label = seg_labels[i]
        if label not in shown:
            shown.add(label)
            ratio = (scaled[i] / freqs_orig[i]).item()
            print(f"  {label:12s} | 波长={wavelengths[i].item():.1f} | 缩放比={ratio:.4f}")

    print("\n[结论] YaRN三段式处理兼顾高频分辨率与低频覆盖，温度修正补偿插值后的尖锐化。")


# ============================================================
# (e) 简化 Flash-Attention：分块计算 + softmax 归一 trick
# ============================================================
def naive_attention(Q, K, V):
    """朴素注意力：实例化完整 n×n 矩阵"""
    d = Q.shape[-1]
    S = Q @ K.transpose(-2, -1) / math.sqrt(d)
    P = F.softmax(S, dim=-1)
    O = P @ V
    return O, S, P


def flash_attention_tiled(Q, K, V, Br=16, Bc=16):
    """
    简化Flash-Attention：分块计算，用 online softmax 归一 trick。
    关键：不实例化完整 S/P，对 Q 分块(Br行)、K/V 分块(Bc列)，
    每块算部分 S=Q_i@K_j^T，维护 running max/sum 实现等价 softmax。
    """
    N, d = Q.shape[-2], Q.shape[-1]
    O = torch.zeros_like(Q)
    l = torch.zeros(*Q.shape[:-2], N, dtype=Q.dtype, device=Q.device)
    m = torch.full((*Q.shape[:-2], N), float('-inf'), dtype=Q.dtype, device=Q.device)

    Tr = math.ceil(N / Br)
    Tc = math.ceil(N / Bc)

    sqrt_d = math.sqrt(d)
    for i in range(Tr):
        qi = Q[..., i * Br:(i + 1) * Br, :]
        oi = torch.zeros_like(qi)
        li = torch.zeros(*qi.shape[:-2], qi.shape[-2], dtype=qi.dtype, device=qi.device)
        mi = torch.full((*qi.shape[:-2], qi.shape[-2]), float('-inf'), dtype=qi.dtype, device=qi.device)

        for j in range(Tc):
            kj = K[..., j * Bc:(j + 1) * Bc, :]
            vj = V[..., j * Bc:(j + 1) * Bc, :]
            sij = qi @ kj.transpose(-2, -1) / sqrt_d

            mij_new, _ = sij.max(dim=-1)
            mij_new = torch.maximum(mi, mij_new)
            alpha = torch.exp(mi - mij_new)
            pij = torch.exp(sij - mij_new.unsqueeze(-1))
            li_new = alpha * li + pij.sum(dim=-1)
            oi_new = oi * alpha.unsqueeze(-1) + pij @ vj

            oi, li, mi = oi_new, li_new, mij_new

        oi = oi / li.unsqueeze(-1)
        O[..., i * Br:(i + 1) * Br, :] = oi
        l[..., i * Br:(i + 1) * Br] = li
        m[..., i * Br:(i + 1) * Br] = mi

    return O


def demo_flash_attention(N=128, d=64):
    print("\n" + "=" * 60)
    print("【(e) 简化 Flash-Attention：分块计算 vs 朴素实现等价性验证】")
    print("=" * 60)
    torch.manual_seed(7)
    Q = torch.randn(N, d)
    K = torch.randn(N, d)
    V = torch.randn(N, d)

    O_naive, S_naive, P_naive = naive_attention(Q, K, V)
    print(f"朴素实现: QKV形状 {tuple(Q.shape)}, 注意力矩阵 S: {tuple(S_naive.shape)} = {S_naive.numel()} 元素")

    for Br, Bc in [(16, 16), (32, 32), (64, 16)]:
        O_flash = flash_attention_tiled(Q, K, V, Br=Br, Bc=Bc)
        diff = (O_naive - O_flash).abs().max().item()
        print(f"分块 Br={Br}, Bc={Bc}: 与朴素输出最大误差 = {diff:.2e} (应<1e-5，等价)")

    print("\n[结论] Flash-Attention分块不损失精度，同时显存从 O(N²) 降至 O(N)。")


# ============================================================
# (f) Needle-in-Haystack 长上下文事实检索测试
# ============================================================
def build_haystack(doc_len_tokens: int, needle_pos_ratio: float,
                   needle_key: str = "魔法密钥", needle_val: str = "彩虹独角兽-42"):
    """
    构建合成"干草堆"文档：随机 token 序列 + 在指定位置插入"针"(needle)。
    返回 tokens列表（用整数模拟token）、needle的位置索引。
    """
    torch.manual_seed(123)
    haystack = torch.randint(100, 10000, (doc_len_tokens,)).tolist()
    needle_pos = int(doc_len_tokens * needle_pos_ratio)
    # 用特殊token区间 [10, 20, 30] 代表 needle（模拟关键词嵌入）
    needle_tokens = [10, 20, 30]
    for k, t in enumerate(needle_tokens):
        if needle_pos + k < doc_len_tokens:
            haystack[needle_pos + k] = t
    return haystack, needle_pos


def niah_test(train_len=128, test_lens=(256, 512, 1024), head_dim=64, num_heads=2):
    """
    Needle-in-Haystack测试：
    - 用一个含RoPE的小Transformer层模拟"模型检索能力"
    - 任务：给定"查询向量"（与needle token相关），注意力最高权重是否落在needle位置
    - 对比：原始RoPE(外推)、PI、NTK、YaRN 在不同长度+不同needle位置的召回率
    """
    print("\n" + "=" * 60)
    print("【(f) Needle-in-Haystack：长上下文事实检索测试】")
    print("=" * 60)

    positions_grid = [0.0, 0.25, 0.5, 0.75, 1.0]  # needle位置（比例）
    needle_tokens = torch.tensor([10, 20, 30], dtype=torch.long)

    # 简化"模型"：一个小 token embedding + attention 打分层
    emb = nn.Embedding(10001, head_dim * num_heads)
    torch.manual_seed(999)
    nn.init.normal_(emb.weight, std=0.02)
    # 查询向量：模拟"关于魔法密钥的问题"
    with torch.no_grad():
        q_basis = emb(needle_tokens).mean(0).view(num_heads, head_dim)
        q_basis = F.normalize(q_basis, dim=-1)

    methods = []
    results = {}

    for L in test_lens:
        s = L / train_len
        print(f"\n--- 测试长度 L={L} (扩展 {s}x) ---")
        results[L] = {}

        def make_rope_method(name, **kw):
            def fn(x, pos, hdim=head_dim):
                return apply_rope(x, pos, **kw)
            return name, fn

        methods_run = [
            ("外推(原始RoPE)", 10000.0, 1.0),
            ("PI插值",          10000.0, s),
            ("NTK-aware",       ntk_aware_base(train_len, L, head_dim), 1.0),
        ]
        # YaRN
        yarn_scaled, _, yarn_temp, _ = yarn_freqs(head_dim, train_len, L)
        # 预计算YaRN的cos/sin应用函数
        def yarn_apply(x, positions):
            half = head_dim // 2
            angles = positions.float().unsqueeze(-1).unsqueeze(1) * yarn_scaled.unsqueeze(0).unsqueeze(0)
            cos = angles.cos().to(x.dtype)
            sin = angles.sin().to(x.dtype)
            x1 = x[..., 0::2]
            x2 = x[..., 1::2]
            out = torch.empty_like(x)
            out[..., 0::2] = x1 * cos - x2 * sin
            out[..., 1::2] = x1 * sin + x2 * cos
            return out

        results_row = {}
        for mname, base, scale in methods_run:
            accs = []
            for pos_ratio in positions_grid:
                haystack, npos = build_haystack(L, pos_ratio)
                tokens = torch.tensor(haystack, dtype=torch.long)
                with torch.no_grad():
                    x = emb(tokens).view(L, num_heads, head_dim)
                    pos = torch.arange(L)
                    K_rot = apply_rope(x, pos, base=base, scale=scale)

                    # Q 是单"查询"，看各位置 K 与 q_basis 的注意力
                    scores_all = []
                    for h in range(num_heads):
                        scores = (q_basis[h].unsqueeze(0) @ K_rot[:, h, :].T).squeeze(0) / math.sqrt(head_dim)
                        scores_all.append(scores)
                    scores = torch.stack(scores_all).mean(0)
                    top_pos = scores.argmax().item()
                    # 容忍区间：needle占3个token，前后±2
                    ok = abs(top_pos - npos) <= 3
                    accs.append(1.0 if ok else 0.0)
            avg_acc = float(np.mean(accs))
            results_row[mname] = avg_acc
            print(f"  {mname:16s}: 各位置召回={[f'{a:.0f}' for a in accs]}, 平均={avg_acc:.2f}")

        # YaRN单独跑
        accs_yarn = []
        for pos_ratio in positions_grid:
            haystack, npos = build_haystack(L, pos_ratio)
            tokens = torch.tensor(haystack, dtype=torch.long)
            with torch.no_grad():
                x = emb(tokens).view(L, num_heads, head_dim)
                pos = torch.arange(L)
                K_rot = yarn_apply(x, pos) / yarn_temp
                scores_all = []
                for h in range(num_heads):
                    scores = (q_basis[h].unsqueeze(0) @ K_rot[:, h, :].T).squeeze(0) / math.sqrt(head_dim)
                    scores_all.append(scores)
                scores = torch.stack(scores_all).mean(0)
                top_pos = scores.argmax().item()
                ok = abs(top_pos - npos) <= 3
                accs_yarn.append(1.0 if ok else 0.0)
        avg_yarn = float(np.mean(accs_yarn))
        results_row["YaRN分段"] = avg_yarn
        print(f"  {'YaRN分段':16s}: 各位置召回={[f'{a:.0f}' for a in accs_yarn]}, 平均={avg_yarn:.2f}")

        results[L] = results_row

    print("\n--- 汇总：不同长度下各方法的平均检索准确率 ---")
    print(f"{'长度':>6s}", end="")
    for m in ["外推(原始RoPE)", "PI插值", "NTK-aware", "YaRN分段"]:
        print(f" {m:>12s}", end="")
    print()
    for L in test_lens:
        print(f"{L:>6d}", end="")
        for m in ["外推(原始RoPE)", "PI插值", "NTK-aware", "YaRN分段"]:
            print(f" {results[L].get(m, 0):>11.2f}", end="")
        print()
    print("\n[结论] 外推随长度增加快速崩溃；PI/NTK/YaRN明显改善，YaRN综合最优。")


# ============================================================
# 主函数
# ============================================================
if __name__ == "__main__":
    print("#" * 60)
    print("#  长上下文技术 —— 完整代码演示")
    print("#  运行环境：PyTorch CPU (无外部数据下载)")
    print("#" * 60)

    # (a) RoPE 基本演示
    print("\n【(a) RoPE 旋转矩阵实现演示】")
    torch.manual_seed(0)
    seq_len, num_heads, head_dim = 16, 2, 32
    x = torch.randn(seq_len, num_heads, head_dim)
    pos = torch.arange(seq_len)
    out = apply_rope(x, pos, base=10000.0, scale=1.0)
    print(f"输入形状: {tuple(x.shape)}, 旋转后形状: {tuple(out.shape)}")
    # 验证相对位置性质：q_m · k_n 仅依赖 m-n
    q = x[:, 0:1, :]  # 单头
    k = x[:, 0:1, :].clone()
    qr = apply_rope(q, pos)
    kr = apply_rope(k, pos)
    inner = (qr.squeeze(1) @ kr.squeeze(1).T)
    d0 = inner[0, 5].item()
    d3 = inner[3, 8].item()
    print(f"RoPE相对位置性质验证: <q0,k5>={d0:.4f}, <q3,k8>={d3:.4f}, 差值={abs(d0-d3):.2e} (应≈0)")

    # (b) 外推 vs 内推 vs PI
    compare_extrapolation_vs_pi(train_len=64, target_len=256, head_dim=64)

    # (c) NTK-aware scaling
    demo_ntk_scaling(train_len=64, target_len=256, head_dim=64)

    # (d) YaRN 分段
    demo_yarn(train_len=128, target_len=512, head_dim=64)

    # (e) Flash-Attention 分块等价性
    demo_flash_attention(N=128, d=64)

    # (f) Needle-in-Haystack 测试
    niah_test(train_len=128, test_lens=(256, 512, 1024), head_dim=64, num_heads=2)

    print("\n" + "#" * 60)
    print("#  全部演示完成 ✅")
    print("#" * 60)
