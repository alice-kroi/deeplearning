import torch
from lenet import demo_lenet
from vgg import demo_vgg
from resnet import demo_resnet
from resnet_ablation import compare_residual


def main():
    print("=" * 60)
    print("经典 CNN 架构演示")
    print("=" * 60)

    print("\n" + "#" * 60)
    print("# 第一部分：LeNet")
    print("#" * 60)
    demo_lenet()

    print("\n" + "#" * 60)
    print("# 第二部分：VGG")
    print("#" * 60)
    demo_vgg()

    print("\n" + "#" * 60)
    print("# 第三部分：ResNet")
    print("#" * 60)
    demo_resnet()

    print("\n" + "#" * 60)
    print("# 第四部分：残差连接消融实验")
    print("#" * 60)
    compare_residual()

    print("\n" + "=" * 60)
    print("所有演示完成！")
    print("=" * 60)


if __name__ == "__main__":
    main()