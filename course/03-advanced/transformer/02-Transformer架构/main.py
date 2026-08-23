import torch
import torch.nn as nn
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from transformer import MiniTransformer
from encoder_block import EncoderBlock
from decoder_block import DecoderBlock


def demo_encoder_block():
    print("=" * 60)
    print("【1】Encoder Block")
    print("=" * 60)
    d_model, num_heads, d_ff = 16, 4, 64
    x = torch.randn(2, 6, d_model)
    block = EncoderBlock(d_model, num_heads, d_ff)
    out = block(x)
    print(f"  输入: {list(x.shape)}, 输出: {list(out.shape)}")


def demo_decoder_block():
    print("\n" + "=" * 60)
    print("【2】Decoder Block")
    print("=" * 60)
    d_model, num_heads, d_ff = 16, 4, 64
    x = torch.randn(2, 5, d_model)
    enc_out = torch.randn(2, 6, d_model)
    block = DecoderBlock(d_model, num_heads, d_ff)
    out = block(x, enc_out)
    print(f"  解码器输入: {list(x.shape)}, 编码器输出: {list(enc_out.shape)}")
    print(f"  解码器输出: {list(out.shape)}")


def demo_full_transformer():
    print("\n" + "=" * 60)
    print("【3】完整 Mini Transformer")
    print("=" * 60)
    vocab_size, d_model, num_heads, d_ff = 32, 16, 4, 64
    num_layers, max_len = 2, 16
    model = MiniTransformer(vocab_size, d_model, num_heads, d_ff, num_layers, max_len)
    x = torch.randint(0, vocab_size, (2, 8))
    logits = model(x)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  词表: {vocab_size}, d_model: {d_model}, 层数: {num_layers}")
    print(f"  参数量: {total_params:,}")
    print(f"  输入: {list(x.shape)}, 输出: {list(logits.shape)}")


def main():
    print("=" * 60)
    print("  Transformer 架构 — 完整演示")
    print("=" * 60)
    demo_encoder_block()
    demo_decoder_block()
    demo_full_transformer()

    print("\n" + "=" * 60)
    print("【4】序列复制任务训练")
    print("=" * 60)
    from sequence_copy import train_sequence_copy
    train_sequence_copy()

    print("\n" + "=" * 60)
    print("  所有演示完成！")
    print("=" * 60)


if __name__ == "__main__":
    main()