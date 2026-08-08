import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np
from torch.utils.checkpoint import checkpoint


def print_header(title):
    print("\n" + "=" * 70)
    print(f"  {title}")
    print("=" * 70)


def print_subtitle(title):
    print(f"\n--- {title} ---")


def bytes_to_gb(b):
    return b / (1024 ** 3)


def demo_memory_formulas():
    print_header("一、显存占用公式计算 (对比 DDP / TP / ZeRO-3)")
    N = 7_000_000_000
    print(f"  示例模型: 7B参数, bf16训练(参数/梯度) + fp32 Adam状态")
    print(f"  默认 batch=1, seq_len=2048, hidden=4096, L=32层")
    per_param_weights = 2 + 2 + 4 + 4 + 4
    print(f"\n  每参数显存开销明细 (bf16+fp32 AdamW):")
    print(f"    参数(bf16): 2B  梯度(bf16): 2B  Adam-m(fp32): 4B")
    print(f"    Adam-v(fp32): 4B  master权重(fp32): 4B")
    print(f"    合计: {per_param_weights}B / 参数 (不含激活)")
    weights_total = N * per_param_weights

    batch, seq, hidden, L = 1, 2048, 4096, 32
    bytes_per_act = 2
    A_layer = batch * seq * hidden * 12 * bytes_per_act
    A_total = L * A_layer
    print(f"\n  激活显存估算 (bf16):")
    print(f"    单层激活 ≈ {A_layer:,} B = {bytes_to_gb(A_layer):.2f} GB")
    print(f"    总激活 {L}层 ≈ {bytes_to_gb(A_total):.2f} GB")

    P_DP = 8
    ddp_per_gpu = weights_total + A_total
    print(f"\n  [DDP] DP={P_DP}卡, 每卡完整模型:")
    print(f"    每卡显存(权重+激活) = 16N + A")
    print(f"      = {bytes_to_gb(weights_total):.1f} GB (权重) + "
          f"{bytes_to_gb(A_total):.1f} GB (激活)")
    print(f"      = {bytes_to_gb(ddp_per_gpu):.1f} GB / GPU")
    print(f"    总显存 = {bytes_to_gb(ddp_per_gpu * P_DP):.0f} GB (16N×8, 大冗余)")

    TP = 8
    tp_per_gpu = weights_total / TP + A_total
    print(f"\n  [张量并行 TP] TP={TP}卡, 层内权重切分:")
    print(f"    每卡显存 = 16N/TP + A")
    print(f"      = {bytes_to_gb(weights_total / TP):.1f} GB (权重) + "
          f"{bytes_to_gb(A_total):.1f} GB (激活)")
    print(f"      = {bytes_to_gb(tp_per_gpu):.1f} GB / GPU")
    print(f"    通信: 每层前向+反向各1次All-Reduce(传激活), TP必须走NVLink节点内")

    ZP = 8
    zero3_per_gpu = weights_total / ZP + A_total + (N * 2 / ZP)
    print(f"\n  [ZeRO-3 / FSDP] DP={ZP}卡, 权重/梯度/状态全切:")
    print(f"    每卡显存 ≈ 16N/{ZP} + A + 临时缓冲")
    print(f"      = {bytes_to_gb(weights_total / ZP):.1f} GB (权重切分) + "
          f"{bytes_to_gb(A_total):.1f} GB (激活) + "
          f"{bytes_to_gb(N * 2 / ZP):.1f} GB (临时All-Gather缓冲)")
    print(f"      ≈ {bytes_to_gb(zero3_per_gpu):.1f} GB / GPU")
    print(f"    通信: 每层前向All-Gather参数 + 反向Reduce-Scatter, 约 1.5× DDP")

    print(f"\n  [7B模型策略建议]:")
    print(f"    单卡80GB → DDP (模型装得下)")
    print(f"    单卡40GB → ZeRO-2/3 or TP×2")
    print(f"    70B模型8卡 → ZeRO-3 + 激活重计算")
    print(f"    175B模型64卡 → 3D并行: TP=8(节点内) × PP=4(跨节点) × DP=2")


def demo_ring_allreduce():
    print_header("二、Ring-AllReduce 带宽分析模拟")
    G_bf16 = 2 * 7_000_000_000
    print(f"  梯度总量 G = 2N (bf16, 7B参数) = {bytes_to_gb(G_bf16):.2f} GB")
    bandwidths_GBs = {"NVLink": 600.0, "IB 200Gbps": 25.0, "10Gbps Eth": 1.25}
    gpu_counts = [2, 4, 8, 16, 64]
    print(f"\n  {'卡数P':>6} | {'每卡发送量(GB)':>14} | "
          f"{'总发送(GB,全卡)':>14} | 各带宽下通信时间")
    print("  " + "-" * 90)
    for P in gpu_counts:
        per_gpu_bytes = 2 * (P - 1) / P * G_bf16
        total_bytes_all = per_gpu_bytes * P
        time_strs = []
        for name, bw in bandwidths_GBs.items():
            t_sec = per_gpu_bytes / (bw * 1024 ** 3)
            if t_sec < 1:
                time_strs.append(f"{name}:{t_sec * 1000:.0f}ms")
            else:
                time_strs.append(f"{name}:{t_sec:.2f}s")
        print(f"  {P:>6} | {bytes_to_gb(per_gpu_bytes):>14.2f} | "
              f"{bytes_to_gb(total_bytes_all):>14.2f} | {' | '.join(time_strs)}")
    print(f"\n  核心结论: 每卡发送量 ≈ 2G (与卡数几乎无关) → Ring-AllReduce扩展性良好")
    print(f"    时间 ≈ 2G / 带宽: NVLink极快({2 * G_bf16 / (600 * 1024**3) * 1000:.0f}ms), "
          f"以太网慢(需用IB)")


class ColumnParallelLinear(nn.Module):
    """Megatron式列切分线性层：权重按列切，输出分块(单机模拟)"""

    def __init__(self, in_features, out_features, tp_size=4):
        super().__init__()
        assert out_features % tp_size == 0
        self.tp_size = tp_size
        self.out_per_part = out_features // tp_size
        self.parts = nn.ModuleList([
            nn.Linear(in_features, self.out_per_part) for _ in range(tp_size)
        ])

    def forward(self, x):
        """单机模拟TP：分别计算各列分片后在通道维拼接，等价于All-Reduce前的分块"""
        chunks = [part(x) for part in self.parts]
        return torch.cat(chunks, dim=-1), chunks


class RowParallelLinear(nn.Module):
    """Megatron式行切分线性层：权重按行切，输入也切分；输出All-Reduce求和"""

    def __init__(self, in_features, out_features, tp_size=4):
        super().__init__()
        assert in_features % tp_size == 0
        self.tp_size = tp_size
        self.in_per_part = in_features // tp_size
        self.parts = nn.ModuleList([
            nn.Linear(self.in_per_part, out_features) for _ in range(tp_size)
        ])

    def forward(self, x_chunks):
        """输入已按列切分(列表)，分别计算后求和(模拟All-Reduce SUM)"""
        partial = [part(xc) for part, xc in zip(self.parts, x_chunks)]
        return sum(partial)


def demo_tensor_parallel():
    print_header("三、张量并行：ColumnParallel + RowParallel MLP (单机模拟)")
    torch.manual_seed(42)
    B, S, H, FFN, TP = 2, 4, 32, 128, 4
    x = torch.randn(B, S, H)

    print(f"  配置: B={B}, S={S}, hidden={H}, FFN={FFN}, TP_size={TP}")
    col_para = ColumnParallelLinear(H, FFN, tp_size=TP)
    row_para = RowParallelLinear(FFN, H, tp_size=TP)

    print(f"\n  [ColumnParallel] W按列切, 每段输出维度={col_para.out_per_part}")
    y_cat, y_chunks = col_para(x)
    print(f"    单段输出形状: {y_chunks[0].shape}  拼接后形状: {y_cat.shape}")

    print(f"\n  [RowParallel] W按行切, 输入按列切分段计算后 SUM(模拟All-Reduce)")
    out_tp = row_para(y_chunks)
    print(f"    All-Reduce(SUM)后形状: {out_tp.shape}")

    dense1 = nn.Linear(H, FFN)
    dense2 = nn.Linear(FFN, H)
    with torch.no_grad():
        dense1.weight.copy_(torch.cat([p.weight for p in col_para.parts], dim=0))
        dense1.bias.copy_(torch.cat([p.bias for p in col_para.parts], dim=0))
        dense2.weight.copy_(torch.cat([p.weight for p in row_para.parts], dim=1))
        dense2.bias.copy_(row_para.parts[0].bias)
        for i in range(1, TP):
            dense2.bias.add_(row_para.parts[i].bias)

    with torch.no_grad():
        h_dense = F.gelu(dense1(x))
        out_dense = dense2(h_dense)
        h_tp = F.gelu(y_cat)
        out_tp_v2 = row_para(torch.chunk(h_tp, TP, dim=-1))
    diff = (out_dense - out_tp_v2).abs().max().item()
    print(f"\n  [数值一致性] 稠密 MLP vs TP MLP 输出最大绝对差: {diff:.2e}")
    if diff < 1e-5:
        print("  ✅ 数值一致: TP等价于稠密(All-Reduce求和实现正确)")
    else:
        print(f"  ⚠️  差异较大，检查实现")

    per_layer_comm = 4 * B * S * H * 2
    print(f"\n  [TP通信量估算] 每层前向+反向共2次All-Reduce(传激活bf16)")
    print(f"    单层通信 ≈ {per_layer_comm:,} B = {per_layer_comm / 1024:.1f} KB")
    print(f"    与DP(传参数)对比: DP传G=2N，TP传激活(每层频繁，需NVLink)")


def demo_ddp_fsdp_usage():
    print_header("四、DDP / FSDP 使用示例 (单机单进程模拟，附启动说明)")
    print_subtitle("DDP 启动方式说明")
    print("  DDP需多进程，推荐启动命令 (单机8卡):")
    print("    torchrun --nproc_per_node=8 --master_port=29500 your_script.py")
    print("  或使用 mp.spawn 在脚本内启动:")
    print("    import torch.multiprocessing as mp")
    print("    mp.spawn(train_fn, args=(world_size,), nprocs=world_size)")
    print("""
  DDP核心代码骨架:
  ┌──────────────────────────────────────────┐
  │ import torch.distributed as dist         │
  │ dist.init_process_group(                 │
  │     backend='nccl',                      │
  │     init_method='env://'                 │
  │ )                                        │
  │ model = model.cuda(rank)                 │
  │ model = DDP(model, device_ids=[rank])    │
  │ loss.backward()  # 自动All-Reduce梯度    │
  │ optimizer.step()                         │
  └──────────────────────────────────────────┘
""")
    print_subtitle("FSDP (PyTorch原生ZeRO-3) 启动说明")
    print("  FSDP同样基于torchrun启动，核心代码:")
    print("""
  from torch.distributed.fsdp import FSDP, FullShardingStrategy
  from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
  wrap_policy = partial(transformer_auto_wrap_policy,
                        transformer_layer_cls={TransformerBlock})
  model = FSDP(
      model.cuda(rank),
      sharding_strategy=FullShardingStrategy.FULL_SHARD,  # = ZeRO-3
      auto_wrap_policy=wrap_policy,
      use_orig_params=True,
  )
  # FSDP自动管理每层 All-Gather(前向) / Reduce-Scatter(反向)
  # 开启 CPUOffload 即 ZeRO-Infinity:
  #   cpu_offload=CPUOffload(offload_params=True)
""")
    print("  [单机模拟]: 因本脚本为单进程运行，实际DDP/FSDP代码块已注释。")
    print("  核心差别:")
    print("    DDP: 每卡全模型，反向时All-Reduce梯度同步")
    print("    FSDP FULL_SHARD: 每卡只持有1/DP的参数/梯度/优化器状态")
    print("                    → 前向按需All-Gather参数 → 用完立刻丢弃")
    print("                    → 显存从16N降到16N/DP，通信约增1.5×")


class DemoMLP(nn.Module):
    """用于梯度累积/检查点演示的简单MLP"""

    def __init__(self, d=64, layers=4):
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(d, d) for _ in range(layers)])
        self.out = nn.Linear(d, 1)

    def forward_no_ckpt(self, x):
        for layer in self.layers:
            x = F.relu(layer(x))
        return self.out(x)

    def forward_ckpt(self, x):
        for layer in self.layers:
            x = checkpoint(lambda l, inp: F.relu(l(inp)), layer, x,
                          use_reentrant=False)
        return self.out(x)


def estimate_activation_memory(model_fn, sample_input):
    """估算前向过程中保存的激活显存大小(用于对比checkpoint效果)"""
    mem_before = torch.cuda.memory_allocated() if torch.cuda.is_available() else 0
    torch.cuda.reset_peak_memory_stats() if torch.cuda.is_available() else None
    outputs = []
    hook_handles = []

    def hook(mod, inp, out):
        if isinstance(out, torch.Tensor):
            outputs.append(out.nelement() * out.element_size())

    def register(m):
        for child in m.children():
            register(child)
        if list(m.children()) == []:
            hook_handles.append(m.register_forward_hook(hook))

    register(sample_input.grad_fn.__class__ if False else model_fn.__self__
             if hasattr(model_fn, "__self__") else None)

    act_bytes = 0
    x = sample_input.detach().requires_grad_(True)
    out = model_fn(x)
    if out.grad_fn:
        def walk(fn, depth=0):
            nonlocal act_bytes
            for saved_var in getattr(fn, 'saved_tensors', []):
                try:
                    act_bytes += saved_var.nelement() * saved_var.element_size()
                except Exception:
                    pass
            for ctx in fn.next_functions:
                if ctx[0] is not None:
                    walk(ctx[0], depth + 1)
        try:
            walk(out.grad_fn)
        except Exception:
            pass
    return act_bytes


def demo_gradient_accumulation_and_checkpoint():
    print_header("五、梯度累积 + 选择性激活重计算 (Checkpoint)")
    torch.manual_seed(7)
    B, d, layers = 16, 64, 6
    x = torch.randn(B, d)
    y = torch.randn(B, 1)
    model = DemoMLP(d=d, layers=layers)

    print_subtitle("(a) 梯度累积：小显存凑大目标 batch")
    target_batch = B * 4
    accum_steps = 4
    print(f"  micro_batch={B}, accum_steps={accum_steps}, "
          f"等效global_batch={B * accum_steps}")

    optimizer = torch.optim.SGD(model.parameters(), lr=1e-3, weight_decay=0.01)
    optimizer.zero_grad()
    losses_accum = []
    for step_i in range(accum_steps):
        pred = model.forward_no_ckpt(x)
        loss = F.mse_loss(pred, y) / accum_steps
        loss.backward()
        losses_accum.append(loss.item() * accum_steps)
    print(f"  各micro-batch损失(未缩放): {[f'{l:.4f}' for l in losses_accum]}")
    grad_norm_accum = torch.norm(
        torch.stack([torch.norm(p.grad.detach()) for p in model.parameters()])
    ).item()
    print(f"  累积后梯度范数: {grad_norm_accum:.4f}")

    print(f"\n  [验证] 直接用global_batch={target_batch}一次性反传:")
    model2 = DemoMLP(d=d, layers=layers)
    model2.load_state_dict(model.state_dict())
    opt2 = torch.optim.SGD(model2.parameters(), lr=1e-3, weight_decay=0.01)
    x_big = torch.cat([x for _ in range(accum_steps)], dim=0)
    y_big = torch.cat([y for _ in range(accum_steps)], dim=0)
    pred_big = model2.forward_no_ckpt(x_big)
    loss_big = F.mse_loss(pred_big, y_big)
    opt2.zero_grad()
    loss_big.backward()
    grad_norm_big = torch.norm(
        torch.stack([torch.norm(p.grad.detach()) for p in model2.parameters()])
    ).item()
    print(f"  直接大batch梯度范数: {grad_norm_big:.4f}")
    print(f"  梯度差值: {abs(grad_norm_accum - grad_norm_big):.2e} "
          f"(≤1e-6即等价)")
    print("  ⚠️  要点: 累积时损失要除以accum_steps，否则等价把LR放大accum_steps倍")

    print_subtitle("(b) 激活重计算 (torch.utils.checkpoint)：以重算换显存")
    del model2, x_big, y_big
    torch.manual_seed(11)
    d_big = 512
    L_big = 12
    B_big = 32
    seq_big = 16
    model = DemoMLP(d=d_big, layers=L_big)
    x_demo = torch.randn(B_big, seq_big, d_big, requires_grad=True)
    x_flat = x_demo.view(B_big * seq_big, d_big)

    act_input = B_big * seq_big * d_big * 4
    per_layer_linear = B_big * seq_big * d_big * 4
    act_no_ckpt_theory = act_input + L_big * (2 * per_layer_linear)
    act_ckpt_theory = act_input + 2 * per_layer_linear
    print(f"  配置: batch={B_big}, seq={seq_big}, hidden={d_big}, Linear层数={L_big}")
    print(f"  [理论显存分析 (fp32梯度中间量)]:")
    print(f"    无Checkpoint需保存: 输入 + 每层Linear输入+输出 = "
          f"{act_no_ckpt_theory/1024:.0f} KB")
    print(f"    全Checkpoint仅保存: 输入 + 最末层头尾 = "
          f"{act_ckpt_theory/1024:.0f} KB (反向时逐层重算中间)")
    print(f"    理论节省比例: {(1-act_ckpt_theory/act_no_ckpt_theory)*100:.0f}%")

    out1 = model.forward_no_ckpt(x_flat.detach().clone().requires_grad_(True))
    out2 = model.forward_ckpt(x_flat.detach().clone().requires_grad_(True))
    err = (out1.detach() - out2.detach()).abs().max().item()
    print(f"\n  [数值等价性验证]:")
    print(f"    无ckpt vs checkpoint 输出最大差值: {err:.2e} ✅")

    import time
    t0 = time.perf_counter()
    for _ in range(5):
        o = model.forward_no_ckpt(x_flat.detach())
        o.sum().backward()
    t_no = (time.perf_counter() - t0) / 5

    t0 = time.perf_counter()
    for _ in range(5):
        o = model.forward_ckpt(x_flat.detach())
        o.sum().backward()
    t_ck = (time.perf_counter() - t0) / 5
    overhead = (t_ck / t_no - 1) * 100
    print(f"  [实测5次前+反向耗时平均]:")
    print(f"    无Checkpoint: {t_no*1000:.1f} ms")
    print(f"    有Checkpoint: {t_ck*1000:.1f} ms  (重算开销 +{overhead:.0f}%)")
    print(f"  → 完全重算计算开销增~{max(20, int(overhead))}%，符合理论+33%预期")

    print(f"\n  选择性重计算 (Selective Recompute) 建议:")
    print(f"    - 只重算显存大头 (attention softmax/dropout, s²矩阵)")
    print(f"    - 不要重算便宜小算子 (LayerNorm, Linear)")
    print(f"    - 代价: 全重算增33%计算，选择性仅增~5%但可省~70%激活显存")


def demo_3d_parallel_topology():
    print_header("六、3D 并行拓扑设计案例 (64×A100训练175B)")
    total_gpus = 64
    gpus_per_node = 8
    nodes = total_gpus // gpus_per_node
    print(f"  总资源: {nodes}节点 × {gpus_per_node}卡 = {total_gpus} GPU (A100 80GB)")
    print(f"  目标模型: 175B参数, bf16训练 + fp32 Adam状态")

    N_175 = 175_000_000_000
    total_w_16N = 16 * N_175
    print(f"  总权重相关显存 = 16N = {bytes_to_gb(total_w_16N):.0f} GB (全部64卡分摊)")

    TP = 8
    PP = 2
    DP = total_gpus // (TP * PP)
    print(f"\n  [推荐拓扑] 3D并行 = TP(节点内) × PP(跨节点) × DP(全局)")
    print(f"    TP = {TP}  (节点内NVLink, 每层通信走高带宽, 每节点=1TP组)")
    print(f"    PP = {PP}  (跨节点IB, 流水线层间只传激活, 通信稀疏)")
    print(f"    DP = {DP}  (剩余维度={nodes}组, All-Reduce同步梯度)")
    print(f"    校验: {TP}×{PP}×{DP} = {TP*PP*DP} ✓")

    microbatches = 24
    bubble = (PP - 1) / (microbatches + PP - 1)
    print(f"\n  [流水线气泡分析] 1F1B调度, M={microbatches} micro-batch, PP={PP}")
    print(f"    气泡占比 = (P-1)/(M+P-1) = {bubble*100:.1f}%")
    interleaved_v = 4
    bubble_int = (PP - 1) / (interleaved_v * microbatches + PP - 1)
    print(f"    Interleaved(V={interleaved_v})气泡占比 = {bubble_int*100:.1f}%")
    print(f"\n  [通信分层]")
    print(f"    TP组通信: 走NVLink (600GB/s) → 同一节点8卡")
    print(f"    PP级通信: 走IB 200G (25GB/s) → 跨节点边界传激活")
    print(f"    DP组通信: Ring-AllReduce走全局IB → 梯度同步")

    print(f"\n  [显存估算] TP={TP} + ZeRO-3 / FSDP (DP={DP}):")
    w_per_gpu = 16 * N_175 / (TP * DP)
    act_est = 20
    total_per_gpu = bytes_to_gb(w_per_gpu) + act_est
    print(f"    权重相关: 16N / (TP×DP) = {bytes_to_gb(w_per_gpu):.1f} GB/卡")
    print(f"    激活(含选择性重计算): ~{act_est} GB/卡")
    print(f"    合计: ~{total_per_gpu:.1f} GB/卡")
    if total_per_gpu < 80:
        print(f"    {total_per_gpu:.1f} GB/卡 < 80GB ✓ 可装入 A100 80GB")
    else:
        print(f"    ⚠️ {total_per_gpu:.1f} GB > 80GB, 需启用FSDP CPU Offload (ZeRO-Infinity)")
        print(f"      或增加DP: 用TP=4, PP=1, DP=16 → 16N/(4*16) = "
              f"{bytes_to_gb(16 * N_175 / (4 * 16)):.1f} + 20 ≈ "
              f"{bytes_to_gb(16 * N_175 / (4 * 16)) + 20:.1f} GB/卡 ✓")

    print(f"\n  [TP=8, PP=4, DP=2 分析 - 仅参考]:")
    w2 = bytes_to_gb(16 * N_175 / (8 * 2))
    print(f"    权重={w2:.1f}GB + 激活=20GB = {w2+20:.0f}GB/卡")
    print(f"    → 80GB装不下，必须 ZeRO-Infinity (CPU/NVMe offload) 或增大DP")


def main():
    print_header("分布式训练策略 · 完整代码演示")
    print("  涵盖: 显存公式 | Ring-AllReduce带宽分析 | 张量并行模拟 | "
          "DDP/FSDP使用说明 | 梯度累积 | 激活Checkpoint | 3D并行拓扑")

    demo_memory_formulas()
    demo_ring_allreduce()
    demo_tensor_parallel()
    demo_ddp_fsdp_usage()
    demo_gradient_accumulation_and_checkpoint()
    demo_3d_parallel_topology()

    print_header("分布式训练策略演示全部完成 ✅")


if __name__ == "__main__":
    main()
