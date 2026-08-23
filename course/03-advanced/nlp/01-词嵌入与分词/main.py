import torch
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bpe_tokenizer import bpe_train, bpe_encode
from word2vec import train_word2vec
from embedding_lookup import EmbeddingLookup, demo_embedding_lookup


def demo_bpe():
    print("=" * 60)
    print("【1】BPE 分词")
    print("=" * 60)
    corpus = ["low", "lower", "lowest", "new", "newer", "newest"]
    merges, encoded = bpe_train(corpus, num_merges=10)
    print(f"  原始语料: {corpus}")
    print(f"  合并规则数: {len(merges)}")
    for word, enc in zip(corpus, encoded):
        print(f"  {word} -> {enc}")


def demo_embedding():
    print("\n" + "=" * 60)
    print("【2】Embedding Lookup")
    print("=" * 60)
    demo_embedding_lookup()


def main():
    print("=" * 60)
    print("  词嵌入与分词 — 完整演示")
    print("=" * 60)
    demo_bpe()
    demo_embedding()

    print("\n" + "=" * 60)
    print("【3】Skip-gram Word2Vec 训练")
    print("=" * 60)
    train_word2vec()

    print("\n" + "=" * 60)
    print("  所有演示完成！")
    print("=" * 60)


if __name__ == "__main__":
    main()