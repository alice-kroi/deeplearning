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


def clm_loss_fn(logits, labels, ignore_index=-100):
    """因果语言建模损失：自回归 shift + 交叉熵

    logits: (B, T, V) 模型输出
    labels: (B, T)    输入token id，将被shift对齐
    """
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()
    loss = F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
        ignore_index=ignore_index,
    )
    return loss


@torch.no_grad()
def compute_ppl(model, input_ids):
    """计算困惑度 PPL = exp(loss)"""
    model.eval()
    logits = model(input_ids)
    if isinstance(logits, (tuple, list)):
        logits = logits[0]
    loss = clm_loss_fn(logits, input_ids)
    ppl = torch.exp(loss).item()
    model.train()
    return ppl


def fim_rearrange(pre_ids, mid_ids, suf_ids, special_tokens):
    """FIM PSM排列: <PREFIX> pre <SUFFIX> suf <MIDDLE> mid <EOT>"""
    PREFIX = special_tokens["<PREFIX>"]
    SUFFIX = special_tokens["<SUFFIX>"]
    MIDDLE = special_tokens["<MIDDLE>"]
    EOT = special_tokens["<EOT>"]
    seq = (
        [PREFIX] + list(pre_ids)
        + [SUFFIX] + list(suf_ids)
        + [MIDDLE] + list(mid_ids)
        + [EOT]
    )
    return torch.tensor(seq, dtype=torch.long)


def warmup_cosine_lr(step, total_steps, warmup_steps, peak_lr, min_lr_ratio=0.01):
    """warmup + cosine 学习率调度（返回当前LR）"""
    min_lr = peak_lr * min_lr_ratio
    if step < warmup_steps:
        return peak_lr * step / max(1, warmup_steps)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + (peak_lr - min_lr) * cosine


def clip_gradients_and_get_norm(model, max_norm=1.0):
    """梯度裁剪并返回裁剪前的总范数"""
    return nn.utils.clip_grad_norm_(model.parameters(), max_norm).item()


class TinyTransformer(nn.Module):
    """极小的Transformer语言模型，用于演示训练流程"""

    def __init__(self, vocab_size=64, hidden=64, num_layers=2, num_heads=4, max_len=64):
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden = hidden
        self.max_len = max_len
        self.token_emb = nn.Embedding(vocab_size, hidden)
        self.pos_emb = nn.Embedding(max_len, hidden)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden, nhead=num_heads, dim_feedforward=hidden * 4,
            batch_first=True, dropout=0.0
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.lm_head = nn.Linear(hidden, vocab_size)

    def forward(self, input_ids, attention_mask=None):
        B, T = input_ids.shape
        pos = torch.arange(T, device=input_ids.device).unsqueeze(0).expand(B, -1)
        x = self.token_emb(input_ids) + self.pos_emb(pos)
        if attention_mask is None:
            attention_mask = torch.triu(
                torch.full((T, T), float('-inf'), device=input_ids.device),
                diagonal=1
            )
        x = self.encoder(x, mask=attention_mask, is_causal=True)
        return self.lm_head(x)


def build_synthetic_dataset(vocab_size=64, seq_len=32, num_samples=512):
    """构造合成数据：每个样本是一个有结构的token序列（便于训练观察）"""
    torch.manual_seed(42)
    data = []
    for i in range(num_samples):
        base = i % (vocab_size // 4)
        seq = [((base * 3 + j) % (vocab_size - 4)) + 4 for j in range(seq_len)]
        data.append(torch.tensor(seq, dtype=torch.long))
    return torch.stack(data)


def demo_clm_loss_and_ppl():
    print_header("一、CLM损失与PPL困惑度计算")
    torch.manual_seed(0)
    vocab_size, hidden, seq_len = 32, 32, 16
    model = TinyTransformer(vocab_size=vocab_size, hidden=hidden, num_layers=1,
                            num_heads=4, max_len=seq_len)
    input_ids = torch.randint(0, vocab_size, (2, seq_len))
    logits = model(input_ids)
    loss = clm_loss_fn(logits, input_ids)
    ppl = torch.exp(loss).item()
    print(f"  输入形状: {input_ids.shape}  logits形状: {logits.shape}")
    print(f"  CLM损失 (交叉熵): {loss.item():.4f}")
    print(f"  困惑度 PPL = exp(loss): {ppl:.4f}")
    print(f"  PPL 范围: 1 (完美) ~ {vocab_size} (随机均匀, 理论上限≈{vocab_size})")
    del model


def demo_fim_rearrange():
    print_header("二、FIM (Fill-in-the-Middle) 数据段重排")
    special_tokens = {"<PREFIX>": 0, "<SUFFIX>": 1, "<MIDDLE>": 2, "<EOT>": 3}
    pre_ids = [10, 11, 12]
    mid_ids = [20, 21]
    suf_ids = [30, 31, 32, 33]
    rearranged = fim_rearrange(pre_ids, mid_ids, suf_ids, special_tokens)
    print(f"  原始分段: pre={pre_ids}, mid={mid_ids}, suf={suf_ids}")
    print(f"  PSM排列: <PREFIX>{special_tokens['<PREFIX>']} pre "
          f"<SUFFIX>{special_tokens['<SUFFIX>']} suf "
          f"<MIDDLE>{special_tokens['<MIDDLE>']} mid <EOT>{special_tokens['<EOT>']}")
    print(f"  重组后序列: {rearranged.tolist()}")
    print(f"  说明: 损失仍用CLM形式，但mid段预测条件同时包含pre+suf，实现双向插入能力。")


def demo_warmup_cosine_schedule():
    print_header("三、Warmup + Cosine 学习率调度")
    total_steps = 200
    warmup_steps = 20
    peak_lr = 3e-4
    steps = list(range(total_steps))
    lrs = [warmup_cosine_lr(s, total_steps, warmup_steps, peak_lr) for s in steps]
    print(f"  总步数={total_steps}, warmup={warmup_steps}, 峰值LR={peak_lr:.2e}")
    print(f"  第 0步 (warmup起点): LR={lrs[0]:.2e}")
    print(f"  第10步 (warmup中间): LR={lrs[10]:.2e}")
    print(f"  第20步 (warmup结束/峰值): LR={lrs[20]:.2e}")
    print(f"  第100步 (余弦中点): LR={lrs[100]:.2e}")
    print(f"  第199步 (余弦终点): LR={lrs[199]:.2e}")
    print("  调度曲线特点: warmup线性升温→余弦平滑衰减到峰值的1%")


def demo_gradient_clipping():
    print_header("四、梯度裁剪 (Gradient Clipping) + 范数监控")
    torch.manual_seed(1)
    model = TinyTransformer(vocab_size=16, hidden=16, num_layers=1, num_heads=4, max_len=8)
    x = torch.randint(0, 16, (4, 8))
    print("  [场景1] 正常小梯度:")
    logits = model(x)
    loss = clm_loss_fn(logits, x)
    model.zero_grad()
    loss.backward()
    norm_before = clip_gradients_and_get_norm(model, max_norm=1.0)
    print(f"    裁剪前梯度总范数: {norm_before:.4f}  (阈值=1.0, 未触发裁剪)")

    print("  [场景2] 人工注入大梯度(模拟损失尖峰):")
    model.zero_grad()
    for p in model.parameters():
        if p.grad is None:
            p.grad = torch.zeros_like(p)
        p.grad.data += 100.0
    norm_before = clip_gradients_and_get_norm(model, max_norm=1.0)
    norm_after = torch.norm(
        torch.stack([torch.norm(p.grad.detach()) for p in model.parameters()])
    ).item()
    print(f"    裁剪前梯度范数: {norm_before:.2f}")
    print(f"    裁剪后梯度范数: {norm_after:.4f}  (被钳制到阈值≈1.0)")
    del model


def demo_training_loop_with_spike():
    print_header("五、完整训练循环：损失尖峰演示与修复")
    torch.manual_seed(123)
    vocab_size, hidden, seq_len = 48, 48, 24
    dataset = build_synthetic_dataset(vocab_size=vocab_size, seq_len=seq_len, num_samples=512)
    model = TinyTransformer(vocab_size=vocab_size, hidden=hidden, num_layers=2,
                            num_heads=4, max_len=seq_len)
    total_steps = 150
    warmup_steps = 10
    spike_step = 30

    print("  === 阶段1: 故意用过大学习率，触发损失尖峰 (LR=1e-2) ===")
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=0.01,
                                  betas=(0.9, 0.999), eps=1e-8)
    batch_size = 32
    running_loss = 0.0
    spike_detected = False
    losses_phase1 = []
    grad_norms_phase1 = []

    for step in range(60):
        idx = torch.randint(0, len(dataset), (batch_size,))
        batch = dataset[idx]
        logits = model(batch)
        loss = clm_loss_fn(logits, batch)
        optimizer.zero_grad()
        loss.backward()
        gnorm = clip_gradients_and_get_norm(model, max_norm=1.0)
        current_lr = warmup_cosine_lr(step, 60, warmup_steps, 1e-2)
        for pg in optimizer.param_groups:
            pg["lr"] = current_lr
        optimizer.step()

        losses_phase1.append(loss.item())
        grad_norms_phase1.append(gnorm)
        running_loss = 0.9 * running_loss + 0.1 * loss.item()

        if step % 10 == 0 or step == spike_step:
            ppl = torch.exp(loss).item()
            print(f"  step={step:3d} | loss={loss.item():.4f} | ppl={ppl:6.2f} | "
                  f"grad_norm={gnorm:.3f} | lr={current_lr:.2e}")

        if step >= spike_step and (loss.item() > 3 * running_loss or torch.isnan(loss)) \
                and not spike_detected:
            spike_detected = True
            print(f"  ⚠️  第{step}步检测到损失尖峰! loss={loss.item():.4f}, "
                  f"running_avg≈{running_loss:.4f}, grad_norm={gnorm:.3f}")
            print("  分析成因: LR过大 → Adam二阶矩被异常梯度污染 → 后续步长失控")

    print("\n  === 阶段2: 修复方案 (降低LR + 调小β2 + 增大eps) 重新训练 ===")
    model2 = TinyTransformer(vocab_size=vocab_size, hidden=hidden, num_layers=2,
                             num_heads=4, max_len=seq_len)
    model2.load_state_dict(
        torch.load(dict(), map_location="cpu"), strict=False
    ) if False else None
    del model
    model = TinyTransformer(vocab_size=vocab_size, hidden=hidden, num_layers=2,
                            num_heads=4, max_len=seq_len)
    peak_lr = 5e-4
    optimizer = torch.optim.AdamW(model.parameters(), lr=peak_lr, weight_decay=0.01,
                                  betas=(0.9, 0.95), eps=1e-6)
    losses_phase2 = []
    for step in range(total_steps):
        idx = torch.randint(0, len(dataset), (batch_size,))
        batch = dataset[idx]
        logits = model(batch)
        loss = clm_loss_fn(logits, batch)
        optimizer.zero_grad()
        loss.backward()
        gnorm = clip_gradients_and_get_norm(model, max_norm=1.0)
        current_lr = warmup_cosine_lr(step, total_steps, warmup_steps, peak_lr)
        for pg in optimizer.param_groups:
            pg["lr"] = current_lr
        optimizer.step()
        losses_phase2.append(loss.item())
        if step % 25 == 0:
            ppl = torch.exp(loss).item()
            print(f"  step={step:3d} | loss={loss.item():.4f} | ppl={ppl:6.2f} | "
                  f"grad_norm={gnorm:.3f} | lr={current_lr:.2e}")

    print(f"\n  [修复总结] 稳定方案要点:")
    print(f"    1. LR 从 1e-2 降至 {peak_lr:.0e}")
    print(f"    2. Adam β2 从 0.999 调小至 0.95 (异常梯度窗口从1000步缩至20步)")
    print(f"    3. eps 从 1e-8 增大至 1e-6 (抑制异常步长)")
    print(f"    4. 配合 grad clip 阈值=1.0 + warmup+cosine 调度")
    print(f"  最终PPL: {torch.exp(torch.tensor(losses_phase2[-5:])).mean():.2f} "
          f"(词表大小={vocab_size})")
    del model


def demo_chinchilla_scaling():
    print_header("六、Chinchilla Scaling Law 计算最优配比")
    compute_flops = 1e23
    print(f"  假设总算力 C = {compute_flops:.0e} FLOPs")
    print(f"  Kaplan (旧): N ∝ C^0.7, D ∝ C^0.3 → 参数过大数据不足")
    print(f"  Chinchilla: N ∝ C^0.5, D ∝ C^0.5 → 等比缩放, D/N ≈ 20")
    N_opt = int((compute_flops / 6) ** 0.5)
    D_opt = int(20 * N_opt)
    print(f"\n  计算最优 (Chinchilla):")
    print(f"    最优参数量 N_opt ≈ {N_opt/1e9:.1f} B")
    print(f"    最优token数 D_opt ≈ {D_opt/1e12:.1f} T (D/N = {D_opt/N_opt:.0f}×)")
    print(f"\n  实践权衡: 推理成本>>训练成本时，应过度训练小模型")
    print(f"    例: Llama-3 8B 训练了 15T tokens (D/N≈1875×，远超20×)")
    print(f"    → 小模型多喂token，推理预算受限时 Pareto 最优")


def main():
    print_header("预训练技术 · 完整代码演示")
    print("  涵盖: CLM损失 | FIM段重排 | Warmup+Cosine调度 | "
          "梯度裁剪+范数 | 损失尖峰演示与修复 | PPL | Chinchilla法则")

    demo_clm_loss_and_ppl()
    demo_fim_rearrange()
    demo_warmup_cosine_schedule()
    demo_gradient_clipping()
    demo_training_loop_with_spike()
    demo_chinchilla_scaling()

    print_header("预训练技术演示全部完成 ✅")


if __name__ == "__main__":
    main()
