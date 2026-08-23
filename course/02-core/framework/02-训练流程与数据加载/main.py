import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from custom_dataset import ToyDataset, demo_dataloader
from training_loop import SimpleMLP, train_one_epoch, evaluate, complete_training
from custom_dataloader import VariableLengthDataset, custom_collate_fn, demonstrate_collate
from checkpoint import demo_checkpoint


def main():
    print("=" * 60)
    print("训练流程与数据加载演示")
    print("=" * 60)

    print("\n" + "#" * 60)
    print("# 第一部分：Dataset 与 DataLoader")
    print("#" * 60)
    demo_dataloader()

    print("\n" + "#" * 60)
    print("# 第二部分：完整训练流程")
    print("#" * 60)
    complete_training()

    print("\n" + "#" * 60)
    print("# 第三部分：自定义 collate_fn")
    print("#" * 60)
    demonstrate_collate()

    print("\n" + "#" * 60)
    print("# 第四部分：Checkpoint 管理")
    print("#" * 60)
    demo_checkpoint()

    print("\n" + "=" * 60)
    print("所有演示完成！")
    print("=" * 60)


if __name__ == "__main__":
    main()