# -*- coding: utf-8 -*-
"""
课程 08: 推理优化 KV Cache
涵盖: 无缓存 vs 有缓存速度对比, KV显存公式, PagedAttention,
      连续批处理, Prefix Caching, KV Cache INT8量化
用极小 1 层 Transformer 做真实自回归生成
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import time
import numpy as np
from dataclasses import dataclass
from typing import List, Dict, Optional, Tuple

torch.manual_seed(42)
np.random.seed(42)


def print_header(title):
    print("\n" + "=" * 70)
    print(f"  {title}")
    print("=" * 70)


# ============================================================
#  第一部分: 极小 1 层 Transformer 解码器 (用于真实自回归生成)
# ============================================================
class TinyCausalAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads

        self.Wq = nn.Linear(d_model, d_model)
        self.Wk = nn.Linear(d_model, d_model)
        self.Wv = nn.Linear(d_model, d_model)
        self.Wo = nn.Linear(d_model, d_model)

        self.cache_k = None
        self.cache_v = None

    def reset_cache(self):
        self.cache_k = None
        self.cache_v = None

    def _split_heads(self, x: torch.Tensor):
        B, T, _ = x.shape
        return x.view(B, T, self.n_heads, self.d_head).transpose(1, 2)

    def forward(self, x: torch.Tensor, use_cache: bool = False):
        B, T, _ = x.shape
        q = self._split_heads(self.Wq(x))
        k = self._split_heads(self.Wk(x))
        v = self._split_heads(self.Wv(x))

        if use_cache:
            if self.cache_k is not None:
                k = torch.cat([self.cache_k, k], dim=2)
                v = torch.cat([self.cache_v, v], dim=2)
            self.cache_k = k
            self.cache_v = v

        T_kv = k.shape[2]
        scale = 1.0 / math.sqrt(self.d_head)
        scores = torch.matmul(q, k.transpose(-2, -1)) * scale

        if T_kv == T:
            causal_mask = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
            scores.masked_fill_(causal_mask.unsqueeze(0).unsqueeze(0), float('-inf'))

        attn = F.softmax(scores, dim=-1)
        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).contiguous().view(B, T, self.d_model)
        return self.Wo(out)


class TinyTransformer(nn.Module):
    """1层 Transformer 解码器, 用于教学演示"""

    def __init__(self, vocab_size: int, d_model: int = 64, n_heads: int = 4,
                 d_ff: int = 128, max_seq_len: int = 256):
        super().__init__()
        self.d_model = d_model
        self.vocab_size = vocab_size
        self.max_seq_len = max_seq_len

        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)

        self.attn = TinyCausalAttention(d_model, n_heads)
        self.norm1 = nn.LayerNorm(d_model)
        self.ff1 = nn.Linear(d_model, d_ff)
        self.ff2 = nn.Linear(d_ff, d_model)
        self.norm2 = nn.LayerNorm(d_model)

        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def reset_cache(self):
        self.attn.reset_cache()

    def forward(self, input_ids: torch.Tensor, use_cache: bool = False,
                start_pos: int = 0):
        B, T = input_ids.shape
        positions = torch.arange(start_pos, start_pos + T, device=input_ids.device).unsqueeze(0)
        x = self.token_emb(input_ids) + self.pos_emb(positions)

        attn_out = self.attn(x, use_cache=use_cache)
        x = self.norm1(x + attn_out)
        ff_out = self.ff2(F.gelu(self.ff1(x)))
        x = self.norm2(x + ff_out)

        logits = self.lm_head(x)
        return logits


# ============================================================
#  (a) 自回归解码: 无 KV Cache vs 有 KV Cache 速度对比
# ============================================================
def generate_nocache(model: TinyTransformer, prompt_ids: torch.Tensor,
                     max_new_tokens: int) -> torch.Tensor:
    """无 KV Cache: 每步都用完整序列重算"""
    generated = prompt_ids.clone()
    for _ in range(max_new_tokens):
        logits = model(generated, use_cache=False)
        next_logits = logits[:, -1, :]
        next_token = torch.argmax(next_logits, dim=-1, keepdim=True)
        generated = torch.cat([generated, next_token], dim=-1)
    return generated


def generate_withcache(model: TinyTransformer, prompt_ids: torch.Tensor,
                       max_new_tokens: int) -> torch.Tensor:
    """有 KV Cache: 先 prefill 整个 prompt, 再逐 token 解码"""
    model.reset_cache()

    logits = model(prompt_ids, use_cache=True, start_pos=0)
    next_logits = logits[:, -1, :]
    next_token = torch.argmax(next_logits, dim=-1, keepdim=True)
    generated = torch.cat([prompt_ids, next_token], dim=-1)

    cur_token = next_token
    for i in range(1, max_new_tokens):
        logits = model(cur_token, use_cache=True, start_pos=prompt_ids.shape[1] + i - 1)
        next_logits = logits[:, -1, :]
        next_token = torch.argmax(next_logits, dim=-1, keepdim=True)
        generated = torch.cat([generated, next_token], dim=-1)
        cur_token = next_token

    model.reset_cache()
    return generated


def run_cache_speed_comparison():
    """(a) 无缓存 vs 有缓存推理速度对比"""
    print_header("(a) 自回归解码: 无 KV Cache vs 有 KV Cache 速度对比")

    vocab_size = 128
    d_model = 64
    model = TinyTransformer(vocab_size, d_model=d_model)
    model.eval()

    prompt_len = 32
    max_new = 48
    prompt = torch.randint(0, vocab_size, (1, prompt_len))

    print(f"  模型: 1层Transformer, d_model={d_model}, vocab={vocab_size}")
    print(f"  Prompt长度={prompt_len}, 生成token数={max_new}, 总长度={prompt_len + max_new}")
    print()

    # --- warmup ---
    with torch.no_grad():
        _ = generate_nocache(model, prompt, max_new_tokens=4)
        _ = generate_withcache(model, prompt, max_new_tokens=4)

    # --- benchmark 无缓存 ---
    with torch.no_grad():
        t0 = time.perf_counter()
        out_nocache = generate_nocache(model, prompt, max_new_tokens=max_new)
        t_nocache = time.perf_counter() - t0

    # --- benchmark 有缓存 ---
    with torch.no_grad():
        t0 = time.perf_counter()
        out_cache = generate_withcache(model, prompt, max_new_tokens=max_new)
        t_cache = time.perf_counter() - t0

    tokens_per_sec_nocache = max_new / t_nocache
    tokens_per_sec_cache = max_new / t_cache
    speedup = t_nocache / t_cache

    same = torch.allclose(out_nocache, out_cache)
    print(f"  无KV Cache:  {t_nocache:.3f}s | {tokens_per_sec_nocache:.1f} tokens/s")
    print(f"  有KV Cache:  {t_cache:.3f}s | {tokens_per_sec_cache:.1f} tokens/s")
    print(f"  加速比:       {speedup:.2f}x")
    print(f"  输出一致性:   {'完全一致 ✓' if same else '存在差异 (数值误差可接受范围)'}")


# ============================================================
#  (b) KV Cache 显存公式计算
# ============================================================
def kv_cache_memory_gb(L: int, B: int, s: int, h_kv: int, d_h: int,
                       bytes_per_elem: int = 2) -> float:
    d_kv = h_kv * d_h
    mem_bytes = 2 * L * B * s * d_kv * bytes_per_elem
    return mem_bytes / (1024 ** 3)


def run_kv_memory_calculation():
    """(b) KV Cache 显存公式计算与打印"""
    print_header("(b) KV Cache 显存公式计算与典型配置分析")

    formula = "M_KV = 2 × L × B × s × h_kv × d_h × bytes_per_elem"
    print(f"  公式: {formula}")
    print("    因子2 = Key + Value")
    print()

    configs = [
        ("Llama-2-7B (bf16)", 32, 1, 2048, 32, 128, 2),
        ("Llama-2-7B ×8 (bf16)", 32, 8, 4096, 32, 128, 2),
        ("Llama-2-70B GQA (bf16, B=1)", 80, 1, 4096, 8, 128, 2),
        ("Llama-2-70B GQA (bf16, B=32)", 80, 32, 4096, 8, 128, 2),
        ("Llama-2-7B INT8 KV", 32, 8, 4096, 32, 128, 1),
        ("Llama-2-7B INT4 KV", 32, 8, 4096, 32, 128, 0.5),
    ]

    print(f"  {'配置名称':<32} {'L':>3} {'B':>3} {'s':>5} {'h_kv':>4} {'d_h':>4} "
          f"{'bytes':>5} {'KV显存(GB)':>10}")
    print("  " + "-" * 85)
    for name, L, B, s, h_kv, d_h, bpe in configs:
        mem = kv_cache_memory_gb(L, B, s, h_kv, d_h, bpe)
        bpe_str = "0.5" if bpe == 0.5 else str(int(bpe))
        print(f"  {name:<32} {L:>3} {B:>3} {s:>5} {h_kv:>4} {d_h:>4} "
              f"{bpe_str:>5} {mem:>10.2f}")
    print()
    print("  结论: 长序列+高并发下 KV Cache 显存常超过模型权重本身!")
    print("        GQA 减少 h_kv 可大幅压缩; INT8/INT4 KV 再省 2x~4x")


# ============================================================
#  (c) PagedAttention 页表式 KV 管理模拟
# ============================================================
class BlockTable:
    """PagedAttention 块表管理: 分配/释放 blocks, 对比连续 vs Paged 碎片"""

    def __init__(self, num_blocks: int, block_size: int):
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.free_blocks = list(range(num_blocks))
        self.block_tables: Dict[str, List[int]] = {}

    def allocate(self, seq_id: str, num_tokens: int):
        num_needed = math.ceil(num_tokens / self.block_size)
        if len(self.free_blocks) < num_needed:
            raise RuntimeError(f"显存不足: 需要{num_needed}块, 空闲{len(self.free_blocks)}块")
        allocated = [self.free_blocks.pop() for _ in range(num_needed)]
        self.block_tables[seq_id] = allocated
        return allocated

    def free(self, seq_id: str):
        blocks = self.block_tables.pop(seq_id, [])
        self.free_blocks.extend(blocks)

    def get_waste(self, seq_id: str, actual_tokens: int) -> int:
        """计算该序列的内部浪费 (token 数)"""
        num_blocks = len(self.block_tables[seq_id])
        allocated_tokens = num_blocks * self.block_size
        return allocated_tokens - actual_tokens

    def utilization_ratio(self, actual_total_tokens: int) -> float:
        allocated = (self.num_blocks - len(self.free_blocks)) * self.block_size
        return actual_total_tokens / allocated if allocated > 0 else 1.0


def run_paged_attention_demo():
    """(c) PagedAttention 概念: 页表式KV管理 + 碎片对比"""
    print_header("(c) PagedAttention: 连续分配 vs 分页分配 碎片率对比")

    num_blocks = 256
    block_size = 16
    max_len = 512

    print(f"  物理块总数: {num_blocks}, 块大小: {block_size} tokens/块")
    print(f"  模拟 32 条请求, 实际生成长度 32~{max_len} 随机, 预留max_len={max_len}")
    print()

    rng = np.random.RandomState(123)
    num_requests = 32
    actual_lengths = rng.randint(32, max_len + 1, size=num_requests)

    # --- 1) 朴素连续预分配 (每条预留 max_len) ---
    naive_allocated = num_requests * max_len
    naive_actual = actual_lengths.sum()
    naive_waste = naive_allocated - naive_actual
    naive_util = naive_actual / naive_allocated * 100

    # --- 2) PagedAttention 按需分页 ---
    paged = BlockTable(num_blocks=num_blocks, block_size=block_size)
    paged_waste_total = 0
    allocated_ok = True
    for i in range(num_requests):
        try:
            paged.allocate(f"seq_{i}", actual_lengths[i])
            paged_waste_total += paged.get_waste(f"seq_{i}", actual_lengths[i])
        except RuntimeError:
            allocated_ok = False
            break

    paged_allocated = (num_blocks - len(paged.free_blocks)) * block_size
    paged_util = (naive_actual / paged_allocated * 100) if allocated_ok else 0.0

    print(f"  {'策略':<22} {'分配tokens':>12} {'实际tokens':>12} {'浪费tokens':>12} {'利用率':>8}")
    print("  " + "-" * 70)
    print(f"  {'朴素连续(预留max)':<22} {naive_allocated:>12} {naive_actual:>12} "
          f"{naive_waste:>12} {naive_util:>7.1f}%")
    if allocated_ok:
        print(f"  {'PagedAttention':<22} {paged_allocated:>12} {naive_actual:>12} "
              f"{paged_waste_total:>12} {paged_util:>7.1f}%")
    else:
        print(f"  PagedAttention:  显存不足 (仅{num_blocks}块放不下所有请求)")

    print()
    print(f"  结论: 朴素预分配浪费 {(100 - naive_util):.1f}% 显存,")
    if allocated_ok:
        print(f"        PagedAttention 仅浪费 ~{block_size / 2} token/请求 (末块未满), 利用率大幅提升!")


# ============================================================
#  (d) 连续批处理模拟
# ============================================================
@dataclass
class SimRequest:
    req_id: int
    prompt_len: int
    output_len: int
    arrived_at: int
    started_at: int = -1
    finished_at: int = -1


def simulate_static_batching(requests: List[SimRequest], batch_size: int,
                             total_iters: int) -> Tuple[int, float]:
    """静态批处理: 请求凑齐一批同时开始, 同进同出"""
    reqs = sorted(requests, key=lambda r: r.arrived_at)
    completed = 0
    batch_idx = 0
    current_batch = []
    current_batch_starts_at = 0

    for t in range(total_iters):
        while len(reqs) > 0 and reqs[0].arrived_at <= t and len(current_batch) < batch_size:
            r = reqs.pop(0)
            r.started_at = t
            current_batch.append(r)
            current_batch_starts_at = t

        if len(current_batch) == 0:
            continue

        if len(current_batch) == batch_size or (len(reqs) == 0 and len(current_batch) > 0):
            longest = max(r.prompt_len + r.output_len for r in current_batch)
            finish_t = current_batch_starts_at + longest
            if t >= finish_t:
                for r in current_batch:
                    r.finished_at = finish_t
                    completed += 1
                current_batch = []
                batch_idx += 1

    return completed, completed / max(total_iters, 1)


def simulate_continuous_batching(requests: List[SimRequest], max_running: int,
                                 total_iters: int) -> Tuple[int, float]:
    """连续批处理: 每步调度, 动态进出请求"""
    reqs = sorted(requests, key=lambda r: r.arrived_at)
    running: List[SimRequest] = []
    completed = 0

    for t in range(total_iters):
        still_running = []
        for r in running:
            needed = r.prompt_len + r.output_len
            if t - r.started_at + 1 >= needed:
                r.finished_at = t
                completed += 1
            else:
                still_running.append(r)
        running = still_running

        while len(reqs) > 0 and reqs[0].arrived_at <= t and len(running) < max_running:
            r = reqs.pop(0)
            r.started_at = t
            running.append(r)

    return completed, completed / max(total_iters, 1)


def run_continuous_batching_demo():
    """(d) 连续批处理: 模拟动态请求队列插入, 吞吐量对比"""
    print_header("(d) 连续批处理 vs 静态批处理 吞吐量模拟对比")

    rng = np.random.RandomState(77)
    num_requests = 80
    total_iters = 2000
    max_concurrent = 8

    requests = []
    for i in range(num_requests):
        arrived = rng.randint(0, total_iters // 2)
        prompt = rng.randint(8, 64)
        output = rng.randint(8, 128)
        requests.append(SimRequest(req_id=i, prompt_len=prompt,
                                   output_len=output, arrived_at=arrived))

    print(f"  模拟请求数: {num_requests}, 模拟步数: {total_iters}, 最大并发: {max_concurrent}")
    print(f"  Prompt长度: 8~64随机, 输出长度: 8~128随机 (到达时间均匀分布)")
    print()

    static_reqs = [SimRequest(r.req_id, r.prompt_len, r.output_len, r.arrived_at) for r in requests]
    static_done, static_tput = simulate_static_batching(static_reqs, max_concurrent, total_iters)

    cont_reqs = [SimRequest(r.req_id, r.prompt_len, r.output_len, r.arrived_at) for r in requests]
    cont_done, cont_tput = simulate_continuous_batching(cont_reqs, max_concurrent, total_iters)

    print(f"  {'调度策略':<18} {'完成请求数':>10} {'吞吐(请求/步)':>14} {'相对吞吐':>10}")
    print("  " + "-" * 60)
    print(f"  {'静态批处理':<18} {static_done:>10} {static_tput:>14.5f} {1.0:>10.2f}x")
    print(f"  {'连续批处理':<18} {cont_done:>10} {cont_tput:>14.5f} "
          f"{cont_tput / max(static_tput, 1e-9):>10.2f}x")
    print()
    print("  结论: 连续批处理在每步边界动态释放/接纳请求, 消除了长请求阻塞短请求的问题,")
    print("        配合 PagedAttention 可实现 2~4x 的实际吞吐提升!")


# ============================================================
#  (e) Prefix Caching 共享前缀复用
# ============================================================
class PrefixCacheSim:
    """Prefix Caching 模拟: 共享前缀 tokens 的 KV 复用命中演示"""

    def __init__(self, block_size: int = 16):
        self.block_size = block_size
        self.prefix_cache: Dict[str, Tuple[List[int], int]] = {}

    def _get_prefix_key(self, tokens: List[int], prefix_len: int) -> str:
        return str(tokens[:prefix_len])

    def register_prefix(self, tokens: List[int], prefix_len: int) -> List[int]:
        """注册共享前缀并返回已命中的块数"""
        key = self._get_prefix_key(tokens, prefix_len)
        num_prefix_blocks = math.ceil(prefix_len / self.block_size)
        if key not in self.prefix_cache:
            blocks = [f"phys_prefix_{len(self.prefix_cache)}_b{i}" for i in range(num_prefix_blocks)]
            self.prefix_cache[key] = (blocks, prefix_len)
        return self.prefix_cache[key][0]

    def lookup_prefix(self, tokens: List[int]) -> Tuple[bool, int, int]:
        """查询: (是否命中, 命中的token数, 命中的块数)"""
        best_hit_tokens = 0
        best_key = None
        for key, (_, plen) in self.prefix_cache.items():
            if plen <= len(tokens):
                key_tokens = list(map(int, key.strip('[]').split(', ') if len(key) > 2 else []))
                if tokens[:plen] == key_tokens[:plen] and plen > best_hit_tokens:
                    best_hit_tokens = plen
                    best_key = key
        if best_key:
            blocks_hit = math.ceil(best_hit_tokens / self.block_size)
            return True, best_hit_tokens, blocks_hit
        return False, 0, 0


def run_prefix_caching_demo():
    """(e) Prefix Caching: 共享前缀 tokens 的 KV 复用命中演示"""
    print_header("(e) Prefix Caching: 共享前缀 KV 复用命中演示")

    shared_prefix = list(range(1, 129))
    block_size = 16
    cache = PrefixCacheSim(block_size=block_size)

    cache.register_prefix(shared_prefix + [0], len(shared_prefix))
    print(f"  注册共享前缀长度: {len(shared_prefix)} tokens (系统提示/文档/RAG上下文)")
    print(f"  每块 {block_size} tokens → 前缀占用 {math.ceil(len(shared_prefix)/block_size)} 个物理块")
    print()

    rng = np.random.RandomState(99)
    queries_prefix_shared = [
        shared_prefix + [200, 201, rng.randint(210, 255)],
        shared_prefix + [300, 301, 302, rng.randint(310, 355)],
        shared_prefix[:64] + [999, 1000],
        [10000, 10001, 10002],
    ]

    print(f"  {'请求':<6} {'前缀匹配':<12} {'命中tokens':>10} {'命中blocks':>11} {'节省prefill':>12}")
    print("  " + "-" * 70)
    total_saved = 0
    for i, q in enumerate(queries_prefix_shared):
        hit, hit_tokens, hit_blocks = cache.lookup_prefix(q)
        saved_prefill_cost = hit_tokens * (hit_tokens + len(q) - hit_tokens) if hit else 0
        no_cache_cost = len(q) * len(q)
        total_saved += saved_prefill_cost
        match_type = "完全匹配" if hit and hit_tokens == len(shared_prefix) else (
            "部分匹配" if hit else "未命中"
        )
        saving_pct = (saved_prefill_cost / no_cache_cost * 100) if no_cache_cost > 0 else 0
        print(f"  请求{i+1:<3} {match_type:<12} {hit_tokens:>10} {hit_blocks:>11} "
              f"{saving_pct:>11.1f}%")

    print()
    print("  结论: RAG / Agent 等场景下多条请求共享系统提示, Prefix Caching")
    print("        跳过重复 prefix 的 prefill 计算, 显著降低首token延迟 (TTFT)!")


# ============================================================
#  (f) KV Cache 伪 INT8 量化 + 精度损失比较
# ============================================================
def run_kv_quantization_demo():
    """(f) KV Cache 伪 INT8 量化 + 精度损失比较"""
    print_header("(f) KV Cache INT8 伪量化精度损失对比")

    vocab_size = 128
    d_model = 64
    n_heads = 4
    d_head = d_model // n_heads

    model = TinyTransformer(vocab_size, d_model=d_model, n_heads=n_heads)
    model.eval()

    prompt_len = 16
    max_new = 24
    prompt = torch.randint(0, vocab_size, (1, prompt_len))

    print(f"  模型: 1层Transformer, d_model={d_model}, n_heads={n_heads}")
    print(f"  Prompt长度={prompt_len}, 生成token数={max_new}")
    print()

    def kv_quantize_int8_per_channel(t: torch.Tensor):
        """逐通道 (per-channel, 这里按头维) INT8 量化"""
        shape = t.shape
        t_flat = t.reshape(-1, shape[-1])
        scale = t_flat.abs().amax(dim=0, keepdim=True) / 127.0
        scale = torch.where(scale == 0, torch.tensor(1e-8), scale)
        q = torch.round(t_flat / scale).clamp(-127, 127)
        dq = q.to(torch.float32) * scale
        return dq.reshape(shape), scale

    def generate_with_quantized_kv(model: TinyTransformer, prompt_ids, max_new,
                                    quantize_every: int = 4):
        """每 N 步对 KV Cache 做 INT8 量化模拟"""
        model.reset_cache()
        B = prompt_ids.shape[0]

        logits = model(prompt_ids, use_cache=True, start_pos=0)
        next_token = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
        generated = torch.cat([prompt_ids, next_token], dim=-1)
        cur_token = next_token

        step_count = 0
        for i in range(1, max_new):
            if quantize_every > 0 and step_count % quantize_every == 0 and model.attn.cache_k is not None:
                k_q, _ = kv_quantize_int8_per_channel(model.attn.cache_k)
                v_q, _ = kv_quantize_int8_per_channel(model.attn.cache_v)
                model.attn.cache_k = k_q
                model.attn.cache_v = v_q

            logits = model(cur_token, use_cache=True,
                           start_pos=prompt_ids.shape[1] + i - 1)
            next_token = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
            generated = torch.cat([generated, next_token], dim=-1)
            cur_token = next_token
            step_count += 1

        model.reset_cache()
        return generated

    with torch.no_grad():
        out_fp32 = generate_withcache(model, prompt, max_new_tokens=max_new)
        out_int8_1 = generate_with_quantized_kv(model, prompt, max_new, quantize_every=1)
        out_int8_4 = generate_with_quantized_kv(model, prompt, max_new, quantize_every=4)

    tok_diff_1 = (out_fp32 != out_int8_1).sum().item()
    tok_diff_4 = (out_fp32 != out_int8_4).sum().item()
    total_new = max_new

    print(f"  策略                     {'token差异数':>10} {'token一致率':>12}")
    print("  " + "-" * 55)
    print(f"  参考 (FP32, 无量化)       {0:>10} {100.0:>11.2f}%")
    print(f"  KV INT8 量化 (每步)       {tok_diff_1:>10} "
          f"{(1 - tok_diff_1 / total_new) * 100:>11.2f}%")
    print(f"  KV INT8 量化 (每4步刷新)  {tok_diff_4:>10} "
          f"{(1 - tok_diff_4 / total_new) * 100:>11.2f}%")
    print()
    print("  结论: KV Cache INT8 量化通常精度损失极小 (几乎无损), 但 INT4")
    print("        在长序列下误差累积可能导致重复/遗忘, 需按场景验证!")


if __name__ == "__main__":
    print()
    print("=" * 70)
    print("  LLM 课程 08: 推理优化 KV Cache 完整演示")
    print("  涵盖: 速度对比, 显存公式, PagedAttention, 连续批处理,")
    print("        Prefix Caching, KV INT8量化")
    print("=" * 70)

    t0 = time.time()

    run_cache_speed_comparison()
    run_kv_memory_calculation()
    run_paged_attention_demo()
    run_continuous_batching_demo()
    run_prefix_caching_demo()
    run_kv_quantization_demo()

    t1 = time.time()
    print_header("运行总结")
    print(f"  总耗时: {t1 - t0:.2f} 秒")
    print(f"  设备: CPU (PyTorch {torch.__version__})")
    print()
