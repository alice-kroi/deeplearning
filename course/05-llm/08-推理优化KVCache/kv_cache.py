import torch
import torch.nn as nn
import math


class KVCache:
    def __init__(self, batch_size: int, num_heads: int, head_dim: int,
                 max_seq_len: int = 512):
        self.max_seq_len = max_seq_len
        shape = (batch_size, num_heads, max_seq_len, head_dim)
        self.k_cache = torch.zeros(shape)
        self.v_cache = torch.zeros(shape)
        self.current_len = 0

    def append(self, new_k: torch.Tensor, new_v: torch.Tensor):
        step = new_k.shape[2]
        end = self.current_len + step
        self.k_cache[:, :, self.current_len:end, :] = new_k
        self.v_cache[:, :, self.current_len:end, :] = new_v
        self.current_len = end
        return self.k_cache[:, :, :end, :], self.v_cache[:, :, :end, :]

    def get(self) -> tuple:
        return self.k_cache[:, :, :self.current_len, :], self.v_cache[:, :, :self.current_len, :]

    def reset(self):
        self.current_len = 0


def run_kv_cache_demo():
    print("=" * 60)
    print("KV Cache 演示")
    print("=" * 60)

    batch, heads, dim, max_len = 2, 4, 64, 32
    cache = KVCache(batch, heads, dim, max_len)

    for step in range(4):
        new_k = torch.randn(batch, heads, 1, dim)
        new_v = torch.randn(batch, heads, 1, dim)
        k, v = cache.append(new_k, new_v)
        print(f"  Step {step}: cache_len={cache.current_len}, k_shape={k.shape}")

    k, v = cache.get()
    print(f"最终缓存: k={k.shape}, v={v.shape}")
    print(f"KV Cache: 缓存历史键值，避免重复计算")


if __name__ == "__main__":
    run_kv_cache_demo()