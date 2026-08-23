import torch
from encoder import demo_encoder
from decoder import demo_decoder
from attention import demo_attention
from seq2seq_demo import train_seq2seq


def main():
    print("=" * 60)
    print("Seq2Seq 与注意力机制演示")
    print("=" * 60)

    print("\n" + "#" * 60)
    print("# 第一部分：编码器")
    print("#" * 60)
    demo_encoder()

    print("\n" + "#" * 60)
    print("# 第二部分：解码器")
    print("#" * 60)
    demo_decoder()

    print("\n" + "#" * 60)
    print("# 第三部分：注意力机制")
    print("#" * 60)
    demo_attention()

    print("\n" + "#" * 60)
    print("# 第四部分：Seq2Seq 完整训练")
    print("#" * 60)
    train_seq2seq()

    print("\n" + "=" * 60)
    print("所有演示完成！")
    print("=" * 60)


if __name__ == "__main__":
    main()