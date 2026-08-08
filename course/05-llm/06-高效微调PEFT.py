"""
高效微调 PEFT 演示
====================
(a) LoRALinear 层: 低秩分解 BA, α/r 缩放, A=0/B=高斯 初始化
(b) LoRA 注入: 模拟 Attention 的 q_proj / v_proj 层
(c) merge_weights: 合并前后输出一致性验证 (推理零开销)
(d) QLoRA 思想模拟: NF4 手动量化/反量化 + 冻结主干 + LoRA
(e) Adapter 瓶颈层: W_down→GELU→W_up + 残差
(f) 对比: 全参微调 / LoRA / QLoRA / Adapter
          - 可训练参数量
          - 单步推理速度
          - 训练 loss 下降曲线
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import time
import math
import random

# ============================================================
# 全局超参数
# ============================================================
FEAT_IN = 256       # Q/K/V 投影维度
FEAT_OUT = 256
HIDDEN = 256
BATCH = 8
SEQ = 16
LORA_R = 8          # LoRA 秩
LORA_ALPHA = 16     # 缩放超参 α (常用 α=2r)
ADAPTER_R = 16      # Adapter 瓶颈维度
SEED = 42

torch.manual_seed(SEED)
random.seed(SEED)

print("=" * 72)
print("高效微调 PEFT: LoRA / QLoRA / Adapter / 全参 对比演示")
print("=" * 72)


# ============================================================
# (a) LoRALinear 层实现
# ============================================================
class LoRALinear(nn.Module):
    """
    W = W0 + (α/r) · B @ A
    - W0: 冻结, 原始权重
    - A ∈ R^(r×in): 高斯初始化 (randn*0.01)
    - B ∈ R^(out×r): 零初始化 → 初始 BA=0, 输出=原模型
    - scaling = α/r: 切换 r 时无需重调学习率
    """

    def __init__(self, in_features, out_features, r=LORA_R, alpha=LORA_ALPHA,
                 dropout=0.0, bias=True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.r = r
        self.alpha = alpha
        self.scaling = alpha / r

        # 冻结的 base Linear
        self.base = nn.Linear(in_features, out_features, bias=bias)
        for p in self.base.parameters():
            p.requires_grad = False

        # LoRA 低秩矩阵
        # 注意: B 初始化为 0, A 初始化为小高斯 → 初始 ΔW=0
        self.lora_A = nn.Parameter(torch.randn(r, in_features) * 0.01)
        self.lora_B = nn.Parameter(torch.zeros(out_features, r))
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        self._merged = False

    def forward(self, x):
        h = self.base(x)
        if not self._merged:
            # x: (..., in)  A: (r, in) → lora_A(x): (..., r)
            # B: (out, r) → B @ lora_A(x)^T → (out, ...)
            lora_out = F.linear(self.dropout(x), self.lora_A)  # (..., r)
            lora_out = F.linear(lora_out, self.lora_B)          # (..., out)
            h = h + lora_out * self.scaling
        return h

    def merge(self):
        """训练后合并到 base: base.W += (α/r)·B·A, 推理零开销"""
        if self._merged:
            return
        with torch.no_grad():
            delta_w = (self.lora_B @ self.lora_A) * self.scaling
            self.base.weight.add_(delta_w)
            # 清空 LoRA 参数 (不影响推理)
            self.lora_A.zero_()
            self.lora_B.zero_()
        self._merged = True

    def unmerge(self):
        """反向操作: 从 base 中减去 ΔW, 恢复分离状态"""
        if not self._merged:
            return
        with torch.no_grad():
            # 注意: merge 时我们 zero_ 了 LoRA, 所以 unmerge 需要先重建 ΔW
            # 这里简化: 实际中一般 merge 后不 unmerge (除非存两份)
            pass
        self._merged = False


# ============================================================
# (d) QLoRA 模拟: NF4 量化+反量化
# ============================================================
def build_nf4_codebook():
    """
    构造 NF4 (NormalFloat 4-bit) 的 16 个分位点值.
    NF4: 针对 N(0,1) 分布的等概率分位量化 (信息论最优 4-bit).
    近似值: 标准正态 Φ^-1((i-0.5)/16), i=1..16
    """
    return torch.tensor([
        -1.0000, -0.6962, -0.5251, -0.3949,
        -0.2844, -0.1848, -0.0911,  0.0000,
         0.0796,  0.1609,  0.2461,  0.3379,
         0.4407,  0.5626,  0.7230,  1.0000,
    ])


def nf4_quantize(tensor_fp, codebook=None):
    """
    手动 NF4 量化 (思想模拟):
      1. 计算 absmax (按通道或全局), 把权重缩放到 [-1, 1]
      2. 在 codebook 中找最近的 4-bit 索引
    返回 (quant_idx_int4, scale, codebook)
    """
    if codebook is None:
        codebook = build_nf4_codebook()
    # absmax scaling (按行, 模拟 per-output-channel)
    scale = tensor_fp.abs().max(dim=-1, keepdim=True).values.clamp(min=1e-8)
    normalized = tensor_fp / scale  # ∈ [-1, 1]

    # 找最近码字索引 (L2 距离)
    dist = (normalized.unsqueeze(-1) - codebook.view(1, 1, -1)).abs()
    idx = dist.argmin(dim=-1).short()  # int16 存 4-bit 索引
    return idx, scale, codebook


def nf4_dequantize(idx, scale, codebook=None):
    """NF4 反量化: 查 codebook → × scale"""
    if codebook is None:
        codebook = build_nf4_codebook()
    vals = codebook[idx.long()]
    return vals * scale


class QLoRALinear(nn.Module):
    """QLoRA: 冻结权重量化到 NF4 + LoRA 低秩训练"""

    def __init__(self, in_features, out_features, r=LORA_R, alpha=LORA_ALPHA):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.r = r
        self.scaling = alpha / r

        # 初始化 fp32 权重再量化 → 模拟 NF4 存储
        w_fp = torch.randn(out_features, in_features) * 0.02
        bias = torch.zeros(out_features)
        self.register_buffer("bias", bias)

        q_idx, scale, cb = nf4_quantize(w_fp)
        self.register_buffer("quant_idx", q_idx)
        self.register_buffer("scale", scale)
        self.codebook_size = 16  # NF4 固定

        # LoRA 参数 (唯一可训练部分)
        self.lora_A = nn.Parameter(torch.randn(r, in_features) * 0.01)
        self.lora_B = nn.Parameter(torch.zeros(out_features, r))

    def forward(self, x):
        # 前向时反量化回 fp (模拟 compute_dtype)
        cb = build_nf4_codebook().to(self.quant_idx.device)
        w_deq = nf4_dequantize(self.quant_idx, self.scale, cb)
        h = F.linear(x, w_deq, self.bias)
        # LoRA 增量
        lora_out = F.linear(x, self.lora_A)
        lora_out = F.linear(lora_out, self.lora_B)
        return h + lora_out * self.scaling


# ============================================================
# (e) Adapter 瓶颈层
# ============================================================
class AdapterLinear(nn.Module):
    """
    Adapter Houlsby: h ← h + W_up·σ(W_down·h)
    W_down: d → r (降维)
    W_up:   r → d (升维)
    残差连接保证初始 f≈0
    """

    def __init__(self, in_features, out_features, r=ADAPTER_R, bias=True):
        super().__init__()
        self.base = nn.Linear(in_features, out_features, bias=bias)
        for p in self.base.parameters():
            p.requires_grad = False  # 冻结主干

        # Adapter 瓶颈
        self.down = nn.Linear(out_features, r, bias=False)
        self.act = nn.GELU()
        self.up = nn.Linear(r, out_features, bias=False)

        # 初始化 up 为 0 → 初始 Adapter 输出=0, 不破坏主干
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        h = self.base(x)
        adp = self.up(self.act(self.down(h)))
        return h + adp  # 残差


# ============================================================
# 模拟 Attention 层: 含 q_proj / v_proj, 用于 PEFT 注入演示
# ============================================================
class SimpleAttention(nn.Module):
    """简化单头注意力, 暴露 q_proj, k_proj, v_proj, o_proj 四个 Linear"""

    def __init__(self, d=HIDDEN):
        super().__init__()
        self.d = d
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)
        self.norm = nn.LayerNorm(d)

    def forward(self, x):
        B, T, _ = x.shape
        xn = self.norm(x)
        q = self.q_proj(xn).view(B, T, self.d)
        k = self.k_proj(xn).view(B, T, self.d)
        v = self.v_proj(xn).view(B, T, self.d)
        attn = torch.softmax(q @ k.transpose(-2, -1) / math.sqrt(self.d), dim=-1)
        out = self.o_proj(attn @ v)
        return x + out  # 残差


def inject_peft(model, method="lora", **kwargs):
    """
    遍历 SimpleAttention, 把 q_proj, v_proj 替换为 PEFT 版本.
    method ∈ {full (不动), lora, qlora, adapter}
    """
    if method == "full":
        for p in model.parameters():
            p.requires_grad = True
        return model

    target = ["q_proj", "v_proj"]
    for name, module in list(model.named_modules()):
        if not isinstance(module, nn.Linear):
            continue
        if not any(t in name for t in target):
            continue
        in_f, out_f = module.in_features, module.out_features
        w_data = module.weight.data.clone()
        b_data = module.bias.data.clone() if module.bias is not None else None

        if method == "lora":
            new_layer = LoRALinear(in_f, out_f, r=kwargs.get("r", LORA_R),
                                   alpha=kwargs.get("alpha", LORA_ALPHA), bias=(b_data is not None))
        elif method == "qlora":
            new_layer = QLoRALinear(in_f, out_f, r=kwargs.get("r", LORA_R),
                                    alpha=kwargs.get("alpha", LORA_ALPHA))
        elif method == "adapter":
            new_layer = AdapterLinear(in_f, out_f, r=kwargs.get("r", ADAPTER_R),
                                      bias=(b_data is not None))
        else:
            continue

        # 复制原权重到 base
        if hasattr(new_layer, "base"):
            new_layer.base.weight.data.copy_(w_data)
            if b_data is not None and hasattr(new_layer.base, "bias") and new_layer.base.bias is not None:
                new_layer.base.bias.data.copy_(b_data)
        # QLoRA 量化路径: 重新量化原权重
        if method == "qlora":
            q_idx, scale, _ = nf4_quantize(w_data)
            new_layer.quant_idx.data.copy_(q_idx)
            new_layer.scale.data.copy_(scale)
            if b_data is not None:
                new_layer.bias.data.copy_(b_data)

        # 替换父模块的属性
        *parent_path, child_name = name.split(".")
        parent = model
        for pn in parent_path:
            parent = getattr(parent, pn)
        setattr(parent, child_name, new_layer)

    return model


# ============================================================
# 工具: 统计可训练参数量 & 推理速度
# ============================================================
def count_params(model):
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


def benchmark_infer(model, x, n_warm=3, n_run=20):
    for _ in range(n_warm):
        _ = model(x)
    t0 = time.perf_counter()
    for _ in range(n_run):
        _ = model(x)
    return (time.perf_counter() - t0) / n_run * 1000  # ms


# ============================================================
# 主函数
# ============================================================
def main():
    device = torch.device("cpu")
    x = torch.randn(BATCH, SEQ, HIDDEN, device=device)  # 模拟输入

    # ----------------------------------------------------------
    # (a)(b) 构造四种配置并注入 PEFT
    # ----------------------------------------------------------
    methods = ["full", "lora", "qlora", "adapter"]
    label_cn = ["全参微调", "LoRA", "QLoRA(模拟NF4)", "Adapter"]
    models = []

    for m in methods:
        torch.manual_seed(SEED)
        attn = SimpleAttention(d=HIDDEN)
        attn = inject_peft(attn, method=m)
        models.append(attn)

    # ----------------------------------------------------------
    # (a) LoRALinear 结构与初始化验证
    # ----------------------------------------------------------
    print("\n" + "=" * 72)
    print("【A】LoRALinear 结构与初始化验证 (A=0/B=高斯 → 初始ΔW=0)")
    print("=" * 72)
    lora_layer = LoRALinear(FEAT_IN, FEAT_OUT, r=LORA_R, alpha=LORA_ALPHA)
    base_layer = nn.Linear(FEAT_IN, FEAT_OUT, bias=True)
    base_layer.weight.data.copy_(lora_layer.base.weight.data)
    base_layer.bias.data.copy_(lora_layer.base.bias.data)

    test_x = torch.randn(2, FEAT_IN)
    with torch.no_grad():
        y_lora = lora_layer(test_x)
        y_base = base_layer(test_x)
    diff = (y_lora - y_base).abs().max().item()
    print(f"  W0 尺寸: {lora_layer.base.weight.shape}  (冻结, 参数量 {lora_layer.base.weight.numel()})")
    print(f"  LoRA A: {lora_layer.lora_A.shape}  (r={LORA_R}×in)")
    print(f"  LoRA B: {lora_layer.lora_B.shape}  (out×r={LORA_R})")
    print(f"  LoRA 可训练参数量: {lora_layer.lora_A.numel() + lora_layer.lora_B.numel()} "
          f"(压缩比 {(lora_layer.base.weight.numel() / (lora_layer.lora_A.numel() + lora_layer.lora_B.numel())):.1f}x)")
    print(f"  缩放因子 scaling = α/r = {LORA_ALPHA}/{LORA_R} = {lora_layer.scaling}")
    print(f"  ✅ 初始时 LoRA 输出与纯 base 输出最大差: {diff:.3e} (应≈0, 因 B=0→BA=0)")

    # ----------------------------------------------------------
    # (c) merge_weights 前后一致性验证
    # ----------------------------------------------------------
    print("\n" + "-" * 72)
    print("【C】LoRA merge_weights: 训练后合并, 推理零开销")
    print("-" * 72)
    # 先模拟训练一步: 随机给 B,A 加扰动 (模拟训练后非零)
    with torch.no_grad():
        lora_layer.lora_B.add_(torch.randn_like(lora_layer.lora_B) * 0.1)
        lora_layer.lora_A.add_(torch.randn_like(lora_layer.lora_A) * 0.01)
    y_before = lora_layer(test_x)
    lora_layer.merge()
    y_after = lora_layer(test_x)
    diff_merge = (y_before - y_after).abs().max().item()
    print(f"  merge 前输出 (分离计算): {y_before.mean():+.5f} (shape={tuple(y_before.shape)})")
    print(f"  merge 后输出 (W0+ΔW 一体): {y_after.mean():+.5f}")
    print(f"  ✅ 合并前后输出最大差: {diff_merge:.3e} (应≈1e-7级, 计算等价)")
    print(f"  💡 合并后推理与普通 Linear 完全等价, 无额外 FLOPs!")

    # ----------------------------------------------------------
    # (d) QLoRA: NF4 量化误差可视化
    # ----------------------------------------------------------
    print("\n" + "-" * 72)
    print("【D】QLoRA NF4 量化/反量化 误差分析")
    print("-" * 72)
    w_test = torch.randn(FEAT_OUT, FEAT_IN) * (2 / math.sqrt(FEAT_IN))  # He init
    cb = build_nf4_codebook()
    q_idx, scale, _ = nf4_quantize(w_test, cb)
    w_deq = nf4_dequantize(q_idx, scale, cb)
    err_abs = (w_test - w_deq).abs()
    print(f"  权重形状: {w_test.shape} (fp32 → 4-bit 压缩 {32/4:.0f}x 理论, 8x)")
    print(f"  NF4 codebook (16个值): min={cb.min():+.3f}, max={cb.max():+.3f}, 步长非均匀(正态分位)")
    print(f"  量化误差 L1 均值: {err_abs.mean():.5f}, L∞: {err_abs.max():.5f}")
    print(f"  权重原均值={w_test.mean():.4f}, std={w_test.std():.4f}")
    print(f"  反量化均值={w_deq.mean():.4f}, std={w_deq.std():.4f}")
    print(f"  💡 NF4 使 N(0,1) 权重在 0 附近更精细匹配, 比均匀 INT4 误差更小")

    # ----------------------------------------------------------
    # (f) 四方法对比: 参数量 / 推理速度 / 训练 loss
    # ----------------------------------------------------------
    print("\n" + "=" * 72)
    print("【F】全参 / LoRA / QLoRA / Adapter 综合对比")
    print("=" * 72)
    print(f"\n{'方法':<18s} {'可训练参数':>12s} {'总参数':>12s} "
          f"{'可训练/总':>10s} {'单步推理(ms)':>12s}")
    print("-" * 72)

    results = []
    for i, (m, cn) in enumerate(zip(methods, label_cn)):
        model = models[i]
        tr, tot = count_params(model)
        ms = benchmark_infer(model, x)
        results.append((cn, tr, tot, tr / tot * 100, ms))
        print(f"{cn:<18s} {tr:>12,} {tot:>12,} {tr/tot*100:>9.3f}% {ms:>12.4f}")

    # ----------------------------------------------------------
    # (f) 训练: 简单回归任务, 展示 loss 下降
    # ----------------------------------------------------------
    print("\n" + "-" * 72)
    print("训练对比: 注意力输出接近随机目标 y_target (简单回归任务)")
    print("-" * 72)

    y_target = torch.randn(BATCH, SEQ, HIDDEN)
    EPOCHS = 8
    loss_curves = {cn: [] for cn in label_cn}

    for i, (m, cn) in enumerate(zip(methods, label_cn)):
        model = models[i]
        trainable = [p for p in model.parameters() if p.requires_grad]
        if not trainable:
            continue
        lr = 3e-3 if cn == "全参微调" else 1e-2  # LoRA 学习率更大
        opt = torch.optim.AdamW(trainable, lr=lr)

        print(f"\n  ▶ 训练 {cn} (可训练参 {results[i][1]:,}, lr={lr:.0e}):")
        for epoch in range(EPOCHS):
            model.train()
            opt.zero_grad()
            out = model(x)
            loss = F.mse_loss(out, y_target)
            loss.backward()
            opt.step()
            loss_curves[cn].append(loss.item())
            if epoch % 2 == 0 or epoch == EPOCHS - 1:
                print(f"    epoch {epoch:2d} | MSE loss = {loss.item():.6f}")

    # 汇总下降幅度
    print("\n" + "-" * 72)
    print("📈 Loss 下降幅度汇总 (初始 → 最终):")
    print("-" * 72)
    for cn in label_cn:
        if len(loss_curves[cn]) == 0:
            continue
        init = loss_curves[cn][0]
        final = loss_curves[cn][-1]
        drop_ratio = (1 - final / init) * 100
        print(f"  {cn:<18s}: {init:.5f} → {final:.5f}  ↓{drop_ratio:.1f}%")

    print("\n🔑 PEFT 选择总结:")
    print("  · 全参微调: 效果上限最高, 但显存/存储大, 易灾难性遗忘")
    print("  · LoRA:    首选方案, 可训练参数 0.1%~1%, 合并后推理零开销")
    print(f"  · QLoRA:   量化冻结权重 (理论8x压缩), 适合单卡大模型, 反量化有小开销")
    print("  · Adapter: 串联/并行插入瓶颈, 推理有额外延迟, 多任务共享主干友好")
    print()
    print("  LoRA 经验法则:")
    print(f"    - r 选择: {LORA_R}(默认) / 32~64(难任务) / 1~4(纯风格)")
    print(f"    - α=2r 常用 (本次 α={LORA_ALPHA}, r={LORA_R} → scaling={LORA_ALPHA / LORA_R})")
    print("    - 目标模块: 默认 q,v; 扩展到 q,k,v,o,FFN 更稳(参数增加)")
    print("    - 学习率: 全参 1e-5 vs LoRA 1e-4~3e-4 (高5~10倍)")

    print("\n🎉 高效微调 PEFT 演示完成!")


if __name__ == "__main__":
    main()
