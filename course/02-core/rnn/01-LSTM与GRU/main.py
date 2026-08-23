import torch
from lstm_manual import demo_lstm
from gru_manual import demo_gru
from rnn_comparison import compare_models, demo_long_range
from sequence_classifier import train_sequence_classifier


def main():
    print("=" * 60)
    print("LSTM 与 GRU 演示")
    print("=" * 60)

    print("\n" + "#" * 60)
    print("# 第一部分：手动 LSTM 实现")
    print("#" * 60)
    demo_lstm()

    print("\n" + "#" * 60)
    print("# 第二部分：手动 GRU 实现")
    print("#" * 60)
    demo_gru()

    print("\n" + "#" * 60)
    print("# 第三部分：RNN/LSTM/GRU 对比")
    print("#" * 60)
    compare_models()
    demo_long_range()

    print("\n" + "#" * 60)
    print("# 第四部分：序列分类任务")
    print("#" * 60)
    train_sequence_classifier()

    print("\n" + "=" * 60)
    print("所有演示完成！")
    print("=" * 60)


if __name__ == "__main__":
    main()