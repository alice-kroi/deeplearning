import torch


class PrefixCache:
    def __init__(self, num_layers: int, num_heads: int, head_dim: int):
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.cache = {}

    def get_or_compute(self, prefix_hash: str, compute_fn):
        if prefix_hash in self.cache:
            return self.cache[prefix_hash], True
        result = compute_fn()
        self.cache[prefix_hash] = result
        return result, False

    def clear(self):
        self.cache.clear()


def run_prefix_caching():
    print("=" * 60)
    print("前缀缓存演示")
    print("=" * 60)

    pc = PrefixCache(2, 4, 64)

    def compute_fn():
        return torch.randn(1, 4, 8, 64), torch.randn(1, 4, 8, 64)

    for i in range(3):
        prefix = f"prefix_{i % 2}"
        result, hit = pc.get_or_compute(prefix, compute_fn)
        print(f"  Query {i}: prefix={prefix}, cache_hit={hit}")

    print(f"缓存大小: {len(pc.cache)} 个前缀")
    print("\n前缀缓存: 相同前缀只计算一次，加速推理")


if __name__ == "__main__":
    run_prefix_caching()