import torch
from typing import List, Tuple, Dict


FIM_SPECIAL_TOKENS = {"<PREFIX>": 0, "<SUFFIX>": 1, "<MIDDLE>": 2, "<EOT>": 3}


def fim_rearrange(
    pre_ids: List[int],
    mid_ids: List[int],
    suf_ids: List[int],
    special_tokens: Dict[str, int] = None,
) -> torch.Tensor:
    if special_tokens is None:
        special_tokens = FIM_SPECIAL_TOKENS
    seq = (
        [special_tokens["<PREFIX>"]]
        + list(pre_ids)
        + [special_tokens["<SUFFIX>"]]
        + list(suf_ids)
        + [special_tokens["<MIDDLE>"]]
        + list(mid_ids)
        + [special_tokens["<EOT>"]]
    )
    return torch.tensor(seq, dtype=torch.long)


def create_fim_batch(
    documents: List[Tuple[List[int], List[int], List[int]]],
    special_tokens: Dict[str, int] = None,
) -> torch.Tensor:
    if special_tokens is None:
        special_tokens = FIM_SPECIAL_TOKENS
    sequences = [fim_rearrange(pre, mid, suf, special_tokens) for pre, mid, suf in documents]
    max_len = max(len(s) for s in sequences)
    padded = torch.zeros(len(sequences), max_len, dtype=torch.long)
    for i, seq in enumerate(sequences):
        padded[i, : len(seq)] = seq
    return padded


def run_fim_demo():
    print("=" * 60)
    print("Fill-in-the-Middle (FIM) 演示")
    print("=" * 60)

    special = {"<PREFIX>": 1000, "<SUFFIX>": 1001, "<MIDDLE>": 1002, "<EOT>": 1003}

    pre = [1, 2, 3, 4]
    mid = [5, 6]
    suf = [7, 8, 9]

    result = fim_rearrange(pre, mid, suf, special)
    print(f"Pre: {pre}")
    print(f"Mid: {mid}")
    print(f"Suf: {suf}")
    print(f"\nPSM 排列结果: {result.tolist()}")
    print(f"序列长度: {len(result)}")

    print("\nFIM 批处理:")
    docs = [
        ([1, 2], [3], [4, 5]),
        ([10, 11, 12], [13, 14], [15]),
        ([20], [21, 22, 23], [24, 25, 26, 27]),
    ]
    batch = create_fim_batch(docs, special)
    print(f"Batch 形状: {batch.shape}")
    print(f"每行前 3 个 token:\n{batch[:, :3]}")

    print("\nFIM 核心思想：")
    print("  1. PSM 排列: <PREFIX> pre <SUFFIX> suf <MIDDLE> mid")
    print("  2. 与 CLM 完全兼容，损失函数不变")
    print("  3. 让 decoder-only 模型获得双向能力")
    print("  4. 代码模型 FIM 比例 10%-50%")


if __name__ == "__main__":
    run_fim_demo()