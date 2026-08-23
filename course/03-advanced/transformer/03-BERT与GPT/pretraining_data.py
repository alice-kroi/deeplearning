import torch
from collections import Counter


def build_synthetic_vocab():
    vocab = {
        0: "[PAD]", 1: "[BOS]", 2: "[EOS]", 3: "[MASK]",
        4: "the", 5: "cat", 6: "sat", 7: "on",
        8: "mat", 9: "dog", 10: "ran", 11: "in",
        12: "park", 13: "bird", 14: "flew", 15: "over",
        16: "tree", 17: "fish", 18: "swam", 19: "river",
        20: "happy", 21: "sad", 22: "big", 23: "small",
        24: "red", 25: "blue", 26: "green", 27: "yellow",
        28: "book", 29: "read", 30: "write", 31: "learn",
    }
    itoc = {v: k for k, v in vocab.items()}
    return vocab, itoc


def generate_synthetic_sequences(num_samples=500, seq_len=8):
    vocab_map, itoc = build_synthetic_vocab()
    word_ids = list(range(4, 32))
    sequences = []
    for _ in range(num_samples):
        seq = [1]
        for _ in range(seq_len):
            seq.append(torch.randint(4, 32, (1,)).item())
        seq.append(2)
        sequences.append(torch.tensor(seq, dtype=torch.long))
    return sequences, vocab_map, itoc


def create_mlm_batch(sequences, mask_id, vocab_size, mask_prob=0.15):
    batch_size = len(sequences)
    max_len = max(s.size(0) for s in sequences)
    padded = torch.zeros(batch_size, max_len, dtype=torch.long)
    for i, seq in enumerate(sequences):
        padded[i, :seq.size(0)] = seq
    mask = torch.rand(batch_size, max_len) < mask_prob
    mask[:, 0] = False
    mask[:, -1] = False
    masked = padded.clone()
    masked[mask] = mask_id
    return masked, padded, mask


if __name__ == "__main__":
    print("=== 合成预训练数据演示 ===")
    sequences, vocab_map, itoc = generate_synthetic_sequences(100, 6)
    print(f"词表大小: {len(vocab_map)}")
    print(f"样本数: {len(sequences)}")
    print(f"示例序列: {sequences[0].tolist()}")
    print(f"  解码: {[itoc.get(x, '?') for x in sequences[0].tolist()]}")

    mask_id = 3
    masked, original, mask = create_mlm_batch(sequences[:4], mask_id, len(vocab_map))
    print(f"\nMLM 批次:")
    print(f"  掩码后: {masked[0].tolist()}")
    print(f"  原始:   {original[0].tolist()}")
    print(f"  掩码位置: {mask[0].tolist()}")