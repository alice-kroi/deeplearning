import torch
from collections import Counter


def get_stats(corpus_chars):
    pairs = Counter()
    for word in corpus_chars:
        for i in range(len(word) - 1):
            pairs[(word[i], word[i + 1])] += 1
    return pairs


def merge_pair(word, pair, new_token):
    result = []
    i = 0
    while i < len(word):
        if i < len(word) - 1 and word[i] == pair[0] and word[i + 1] == pair[1]:
            result.append(new_token)
            i += 2
        else:
            result.append(word[i])
            i += 1
    return result


def bpe_train(corpus, num_merges=20):
    corpus_chars = [list(word) for word in corpus]
    merges = []
    for step in range(num_merges):
        pairs = get_stats(corpus_chars)
        if not pairs:
            break
        best_pair, freq = pairs.most_common(1)[0]
        new_token = best_pair[0] + best_pair[1]
        merges.append((best_pair, new_token))
        corpus_chars = [merge_pair(word, best_pair, new_token) for word in corpus_chars]
    return merges, corpus_chars


def bpe_encode(text, merges):
    chars = list(text)
    for pair, new_token in merges:
        chars = merge_pair(chars, pair, new_token)
    return chars


if __name__ == "__main__":
    print("=== BPE 分词器演示 ===")
    corpus = ["low", "lower", "lowest", "new", "newer", "newest", "wide", "wider", "widest"]
    print(f"原始语料: {corpus}")
    merges, encoded = bpe_train(corpus, num_merges=15)
    print(f"\n学到的 {len(merges)} 个合并规则:")
    for i, (pair, new_token) in enumerate(merges):
        print(f"  {i + 1}. {pair[0]} + {pair[1]} -> {new_token}")
    print(f"\n编码结果:")
    for word, enc in zip(corpus, encoded):
        print(f"  {word} -> {enc}")

    test = "lowest"
    enc_test = bpe_encode(test, merges)
    print(f"\n编码新词 '{test}': {enc_test}")