# -*- coding: utf-8 -*-
"""
课程 07: 模型量化技术
涵盖: 对称/非对称量化, 组量化, GPTQ, AWQ, SmoothQuant, NF4
在小型 MLP 上验证每种量化方法的误差与前向输出差异
"""

import torch
import torch.nn as nn
import math
import time
import numpy as np

torch.manual_seed(42)
np.random.seed(42)

# ============================================================
#  第一部分: 量化基础函数
# ============================================================
def print_header(title):
    print("\n" + "=" * 70)
    print(f"  {title}")
    print("=" * 70)


def sym_quantize(x: torch.Tensor, bits: int = 8):
    """对称量化: z=0, 范围 [-Q, Q]"""
    Q = 2 ** (bits - 1) - 1
    s = x.abs().max() / Q
    q = torch.round(x / s).clamp(-Q, Q)
    return q.to(torch.int8 if bits == 8 else torch.int16), s


def sym_dequantize(q, s):
    """对称反量化"""
    return q.to(torch.float32) * s


def asym_quantize(x: torch.Tensor, bits: int = 8):
    """非对称量化: 范围 [0, Qmax], 含零点 z"""
    Qmax = 2 ** bits - 1
    x_min, x_max = x.min().item(), x.max().item()
    s = (x_max - x_min) / Qmax if (x_max - x_min) > 0 else 1.0
    z = round(-x_min / s)
    z = max(0, min(Qmax, z))
    q = torch.round(x / s + z).clamp(0, Qmax)
    return q.to(torch.uint8 if bits == 8 else torch.int16), s, z


def asym_dequantize(q, s, z):
    """非对称反量化"""
    return (q.to(torch.float32) - z) * s


def per_channel_sym_quantize(W: torch.Tensor, bits: int = 8):
    """逐通道对称量化 (每行独立)"""
    Q = 2 ** (bits - 1) - 1
    s = W.abs().amax(dim=1, keepdim=True) / Q
    s = torch.where(s == 0, torch.tensor(1e-8), s)
    q = torch.round(W / s).clamp(-Q, Q)
    return q.to(torch.int8 if bits == 8 else torch.int16), s


def group_quantize(W: torch.Tensor, bits: int = 4, group_size: int = 128):
    """组量化 (group-wise): 将通道按 group_size 分组, 每组独立量化"""
    n, k = W.shape
    num_groups = (k + group_size - 1) // group_size
    Q = 2 ** (bits - 1) - 1

    W_padded = torch.zeros(n, num_groups * group_size, dtype=W.dtype)
    W_padded[:, :k] = W

    W_reshaped = W_padded.view(n, num_groups, group_size)
    s = W_reshaped.abs().amax(dim=2, keepdim=True) / Q
    s = torch.where(s == 0, torch.tensor(1e-8), s)
    q = torch.round(W_reshaped / s).clamp(-Q, Q)
    return q, s, n, k, num_groups, group_size


def group_dequantize(q, s, n, k, num_groups, group_size):
    """组反量化"""
    W_reshaped = q.to(torch.float32) * s
    W_padded = W_reshaped.view(n, num_groups * group_size)
    return W_padded[:, :k]


def nf4_quantize(x: torch.Tensor):
    """NF4 (Normalized Float 4-bit) 近似量化
    NF4 使用非均匀量化区间, 这里用近似实现
    """
    # NF4 的 16 个量化级别 (标准化后的)
    nf4_levels = torch.tensor([
        -1.0, -0.6962, -0.5251, -0.3949, -0.2844, -0.1848, -0.0911, 0.0,
        0.0796, 0.1609, 0.2461, 0.3379, 0.4407, 0.5626, 0.7230, 1.0
    ], dtype=torch.float32)

    # 按绝对值最大值归一化
    scale = x.abs().max()
    if scale == 0:
        return torch.zeros_like(x, dtype=torch.int8), torch.tensor(0.0)
    x_norm = x / scale

    # 找到最近的 NF4 级别
    diffs = x_norm.unsqueeze(-1) - nf4_levels.unsqueeze(0).unsqueeze(0)
    indices = diffs.abs().argmin(dim=-1).to(torch.int8)
    return indices, scale


def nf4_dequantize(q, scale):
    """NF4 反量化"""
    nf4_levels = torch.tensor([
        -1.0, -0.6962, -0.5251, -0.3949, -0.2844, -0.1848, -0.0911, 0.0,
        0.0796, 0.1609, 0.2461, 0.3379, 0.4407, 0.5626, 0.7230, 1.0
    ], dtype=torch.float32)
    x_norm = nf4_levels[q.long()]
    return x_norm * scale


# ============================================================
#  第二部分: 小型 MLP 模型
# ============================================================
class SmallMLP(nn.Module):
    """用于量化实验的小型 MLP"""

    def __init__(self, in_dim: int = 64, hidden_dim: int = 128, out_dim: int = 32):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, out_dim)
        self.gelu = nn.GELU()

    def forward(self, x):
        x = self.gelu(self.fc1(x))
        x = self.gelu(self.fc2(x))
        x = self.fc3(x)
        return x


# ============================================================
#  第三部分: GPTQ 简化实现
# ============================================================
def sym_quantize_col(col: torch.Tensor, bits: int):
    """单列对称量化 (返回反量化后的值用于比较)"""
    Q = 2 ** (bits - 1) - 1
    s = col.abs().max() / Q
    if s == 0:
        return col
    return torch.round(col / s).clamp(-Q, Q) * s


def gptq_quantize_layer(W: torch.Tensor, X: torch.Tensor, bits: int = 4):
    """GPTQ 逐层量化简化版
    W: (n, k) 权重
    X: (k, m) 校准输入
    核心: 逐列量化 + Hessian 误差补偿
    """
    n, k = W.shape
    H = 2.0 * X @ X.T
    H = H / H.diag().mean()
    H = H + 1e-5 * torch.eye(k)

    W_work = W.clone()
    Q_out = W.clone()

    for i in range(k):
        q_i = sym_quantize_col(Q_out[:, i], bits)
        delta = W_work[:, i] - q_i
        if i + 1 < k:
            ratio = H[i, i + 1:] / H[i, i]
            Q_out[:, i + 1:] = Q_out[:, i + 1:] - torch.outer(delta, ratio)
            W_work[:, i + 1:] = W_work[:, i + 1:] - torch.outer(delta, ratio)
        Q_out[:, i] = q_i

    return Q_out


def rtn_quantize_layer(W: torch.Tensor, bits: int = 4):
    """RTN (Round-To-Nearest) 朴素量化 baseline"""
    n, k = W.shape
    Q_out = torch.zeros_like(W)
    for j in range(n):
        Q_out[j] = sym_quantize_col(W[j], bits)
    return Q_out


# ============================================================
#  第四部分: AWQ 激活感知缩放
# ============================================================
def awq_search_scale(W: torch.Tensor, X: torch.Tensor, bits: int = 4):
    """AWQ: 搜索最优逐通道缩放因子"""
    a = X.abs().mean(dim=1)
    w_max = W.abs().amax(dim=0)

    best_err = float('inf')
    best_s = torch.ones_like(w_max)

    for alpha in torch.linspace(0.0, 1.0, 21):
        denominator = w_max.pow(1 - alpha)
        denominator = torch.where(denominator == 0, torch.tensor(1e-8), denominator)
        s = (a.pow(alpha) / denominator).clamp(min=1e-5)

        W_scaled = W * s
        X_scaled = X / s.unsqueeze(1)

        W_q = torch.zeros_like(W_scaled)
        for row in range(W_scaled.shape[0]):
            W_q[row] = sym_quantize_col(W_scaled[row], bits)

        W_err = (W_q - W_scaled) * s
        err = W_err.pow(2).mean().item()

        if err < best_err:
            best_err = err
            best_s = s.clone()

    return best_s, best_err


def awq_quantize_layer(W: torch.Tensor, X: torch.Tensor, bits: int = 4):
    """AWQ 量化: 先缩放权重, 再量化"""
    s, _ = awq_search_scale(W, X, bits)
    W_scaled = W * s
    for row in range(W_scaled.shape[0]):
        W_scaled[row] = sym_quantize_col(W_scaled[row], bits)
    return W_scaled / s, s


# ============================================================
#  第五部分: SmoothQuant 难度迁移
# ============================================================
def smoothquant_smooth(W: torch.Tensor, X: torch.Tensor, alpha: float = 0.5):
    """SmoothQuant: 计算逐通道平滑因子 s, 把激活难度迁移到权重"""
    a = X.abs().amax(dim=1)
    w = W.abs().amax(dim=0)

    denom_a = torch.where(a == 0, torch.tensor(1e-8), a.pow(1 - alpha))
    denom_w = torch.where(w == 0, torch.tensor(1e-8), w.pow(1 - alpha))

    numerator = a.pow(alpha)
    numerator = torch.where(numerator == 0, torch.tensor(1e-5), numerator)

    s = (numerator / denom_w).clamp(min=1e-5)
    W_smoothed = W * s
    X_smoothed = X / s.unsqueeze(1)
    return W_smoothed, X_smoothed, s


# ============================================================
#  主实验流程
# ============================================================
def run_quantization_basics():
    """(a) 对称/非对称 INT8 量化基础 + 误差统计"""
    print_header("(a) 量化基础: 对称 vs 非对称 INT8/INT4 误差对比")

    w = torch.randn(1024) * 0.1
    print(f"  测试权重形状: {w.shape}, 范围: [{w.min():.4f}, {w.max():.4f}]")
    print()

    for bits in [8, 4]:
        q_sym, s_sym = sym_quantize(w, bits)
        w_hat_sym = sym_dequantize(q_sym, s_sym)
        err_sym = (w - w_hat_sym).pow(2).mean().sqrt().item()

        q_asym, s_asym, z_asym = asym_quantize(w, bits)
        w_hat_asym = asym_dequantize(q_asym, s_asym, z_asym)
        err_asym = (w - w_hat_asym).pow(2).mean().sqrt().item()

        print(f"  INT{bits:2d} 对称量化 RMSE = {err_sym:.6f}  |  scale = {s_sym:.6f}")
        print(f"  INT{bits:2d} 非对称量化 RMSE = {err_asym:.6f}  |  scale = {s_asym:.6f}, zero_point = {z_asym}")
        print()

    q8, s8 = sym_quantize(w, 8)
    w8 = sym_dequantize(q8, s8)
    err8_mse = (w - w8).pow(2).mean().item()
    q4, s4 = sym_quantize(w, 4)
    w4 = sym_dequantize(q4, s4)
    err4_mse = (w - w4).pow(2).mean().item()
    print(f"  INT4 MSE / INT8 MSE = {err4_mse / err8_mse:.2f}x (理论值约 256x MSE, 实际受分布影响)")


def run_group_quantization():
    """(b) 组量化 (group-wise)"""
    print_header("(b) 组量化 (group-wise quantization)")

    W = torch.randn(64, 256) * 0.05
    print(f"  权重矩阵形状: {W.shape}")
    print()

    for group_size in [256, 128, 64, 32]:
        q, s, n, k, ng, gs = group_quantize(W, bits=4, group_size=group_size)
        W_hat = group_dequantize(q, s, n, k, ng, gs)
        err = (W - W_hat).pow(2).mean().sqrt().item()

        q_per_tensor, s_per = sym_quantize(W, bits=4)
        W_pt = sym_dequantize(q_per_tensor, s_per)
        err_pt = (W - W_pt).pow(2).mean().sqrt().item()

        print(f"  group_size={group_size:3d} | INT4组量化 RMSE = {err:.6f} "
              f"| 逐张量RMSE = {err_pt:.6f} | 改进: {(1 - err / err_pt) * 100:.1f}%")


def run_gptq_awq_comparison():
    """(c) GPTQ + (d) AWQ: 在 MLP 的一层上对比 RTN / GPTQ / AWQ"""
    print_header("(c)(d) GPTQ vs AWQ vs RTN INT4 量化对比")

    in_dim, hidden_dim = 64, 128
    batch_size, calib_m = 8, 32

    W = torch.randn(hidden_dim, in_dim) * (2.0 / math.sqrt(in_dim))
    X_calib = torch.randn(in_dim, calib_m) * 0.5

    Y_orig = W @ X_calib
    print(f"  权重形状 W({hidden_dim}, {in_dim}), 校准 X({in_dim}, {calib_m})")
    print()

    # --- RTN baseline ---
    W_rtn = rtn_quantize_layer(W, bits=4)
    Y_rtn = W_rtn @ X_calib
    err_rtn = (Y_orig - Y_rtn).pow(2).mean().sqrt().item()
    w_err_rtn = (W - W_rtn).pow(2).mean().sqrt().item()
    print(f"  RTN INT4:      权重RMSE={w_err_rtn:.6f} | 输出RMSE={err_rtn:.6f}")

    # --- GPTQ ---
    W_gptq = gptq_quantize_layer(W, X_calib, bits=4)
    Y_gptq = W_gptq @ X_calib
    err_gptq = (Y_orig - Y_gptq).pow(2).mean().sqrt().item()
    w_err_gptq = (W - W_gptq).pow(2).mean().sqrt().item()
    print(f"  GPTQ INT4:     权重RMSE={w_err_gptq:.6f} | 输出RMSE={err_gptq:.6f} "
          f"| 输出误差降低: {(1 - err_gptq / err_rtn) * 100:.1f}%")

    # --- AWQ ---
    W_awq, s_awq = awq_quantize_layer(W, X_calib, bits=4)
    Y_awq = W_awq @ X_calib
    err_awq = (Y_orig - Y_awq).pow(2).mean().sqrt().item()
    w_err_awq = (W - W_awq).pow(2).mean().sqrt().item()
    print(f"  AWQ INT4:      权重RMSE={w_err_awq:.6f} | 输出RMSE={err_awq:.6f} "
          f"| 输出误差降低: {(1 - err_awq / err_rtn) * 100:.1f}%")


def run_smoothquant():
    """(e) SmoothQuant: 激活离群点难度迁移 + 量化效果对比"""
    print_header("(e) SmoothQuant 激活难度迁移效果验证")

    n, k, m = 64, 32, 16
    W = torch.randn(n, k) * 0.02

    X = torch.randn(k, m) * 0.3
    outlier_channels = [3, 7, 12]
    for ch in outlier_channels:
        X[ch, :] = X[ch, :] * 25.0

    Y_orig = W @ X
    print(f"  权重 W({n},{k}), 激活 X({k},{m})")
    print(f"  注入离群通道: {outlier_channels}, 激活各通道最大幅值:")
    channel_max = X.abs().amax(dim=1)
    for c in outlier_channels:
        print(f"    通道 {c}: {channel_max[c]:.3f} (正常通道约 {channel_max[channel_max < 2].mean():.3f})")
    print()

    def quantize_both(W_q, X_q, bits_w=8, bits_x=8):
        W_q_int = torch.zeros_like(W_q)
        for row in range(W_q.shape[0]):
            Q = 2 ** (bits_w - 1) - 1
            s = W_q[row].abs().max() / Q
            if s > 0:
                W_q_int[row] = torch.round(W_q[row] / s).clamp(-Q, Q) * s

        X_q_int = torch.zeros_like(X_q)
        for row in range(X_q.shape[0]):
            Q = 2 ** (bits_x - 1) - 1
            s = X_q[row].abs().max() / Q
            if s > 0:
                X_q_int[row] = torch.round(X_q[row] / s).clamp(-Q, Q) * s
        return W_q_int, X_q_int

    # --- 直接量化 (无平滑) ---
    W_naive, X_naive = quantize_both(W, X, 8, 8)
    Y_naive = W_naive @ X_naive
    err_naive = (Y_orig - Y_naive).pow(2).mean().sqrt().item()

    # --- SmoothQuant 平滑后量化 ---
    for alpha in [0.25, 0.5, 0.75]:
        W_s, X_s, s_factors = smoothquant_smooth(W, X, alpha=alpha)
        W_sq, X_sq = quantize_both(W_s, X_s, 8, 8)
        Y_sq = W_sq @ X_sq
        err_sq = (Y_orig - Y_sq).pow(2).mean().sqrt().item()
        print(f"  SmoothQuant (α={alpha:.2f}): 输出RMSE = {err_sq:.6f} "
              f"| 改进: {(1 - err_sq / err_naive) * 100:.1f}%")

    print(f"  直接INT8量化 (无平滑):  输出RMSE = {err_naive:.6f}")


def run_nf4_demo():
    """(f) NF4 量化近似"""
    print_header("(f) NF4 (Normalized Float 4-bit) 量化近似")

    W = torch.randn(128, 64) * 0.08
    print(f"  权重矩阵形状: {W.shape}")
    print()

    q_nf4, s_nf4 = nf4_quantize(W)
    W_nf4 = nf4_dequantize(q_nf4, s_nf4)
    err_nf4 = (W - W_nf4).pow(2).mean().sqrt().item()

    q_int4, s_int4 = sym_quantize(W, bits=4)
    W_int4 = sym_dequantize(q_int4, s_int4)
    err_int4 = (W - W_int4).pow(2).mean().sqrt().item()

    print(f"  NF4 近似量化 RMSE = {err_nf4:.6f}")
    print(f"  INT4 对称量化 RMSE = {err_int4:.6f}")
    print(f"  NF4 vs INT4 误差比: {err_nf4 / err_int4:.2f}x (<1 表示 NF4 更优)")


def run_full_mlp_comparison():
    """综合实验: 在完整 MLP 上对比各量化方法的前向输出 L2 差异"""
    print_header("综合: 小型 MLP 全量量化前向输出差异对比")

    in_dim, hidden_dim, out_dim, batch = 64, 128, 32, 4
    model = SmallMLP(in_dim, hidden_dim, out_dim)
    model.eval()

    x_test = torch.randn(batch, in_dim)
    with torch.no_grad():
        y_ref = model(x_test)

    print(f"  MLP 结构: {in_dim}→{hidden_dim}→{hidden_dim}→{out_dim} (batch={batch})")
    print(f"  参考输出 (FP32) 范围: [{y_ref.min():.4f}, {y_ref.max():.4f}]")
    print()

    def apply_sym_int8_linear(layer):
        W = layer.weight.data
        q, s = per_channel_sym_quantize(W, bits=8)
        W_q = q.to(torch.float32) * s
        layer.weight.data = W_q
        return layer

    def apply_group_int4_linear(layer, group_size=128):
        W = layer.weight.data
        q, s, n, k, ng, gs = group_quantize(W, bits=4, group_size=group_size)
        W_q = group_dequantize(q, s, n, k, ng, gs)
        layer.weight.data = W_q
        return layer

    methods = [
        ("INT8 逐通道对称", apply_sym_int8_linear),
        ("INT4 组量化 (g=128)", lambda l: apply_group_int4_linear(l, 128)),
        ("INT4 组量化 (g=32)", lambda l: apply_group_int4_linear(l, 32)),
    ]

    for name, apply_fn in methods:
        m_q = SmallMLP(in_dim, hidden_dim, out_dim)
        m_q.load_state_dict(model.state_dict())
        m_q.eval()
        for layer in [m_q.fc1, m_q.fc2, m_q.fc3]:
            apply_fn(layer)

        with torch.no_grad():
            y_q = m_q(x_test)
        l2_diff = (y_ref - y_q).pow(2).mean().sqrt().item()
        rel_err = l2_diff / y_ref.pow(2).mean().sqrt().item() * 100
        print(f"  {name:20s}: 输出L2差异={l2_diff:.6f} | 相对误差={rel_err:.3f}%")


if __name__ == "__main__":
    print()
    print("=" * 70)
    print("  LLM 课程 07: 模型量化技术 完整演示")
    print("  涵盖: 对称/非对称量化, 组量化, GPTQ, AWQ, SmoothQuant, NF4")
    print("=" * 70)

    t0 = time.time()

    run_quantization_basics()
    run_group_quantization()
    run_gptq_awq_comparison()
    run_smoothquant()
    run_nf4_demo()
    run_full_mlp_comparison()

    t1 = time.time()
    print_header("运行总结")
    print(f"  总耗时: {t1 - t0:.2f} 秒")
    print(f"  设备: CPU (PyTorch {torch.__version__})")
    print()
