import torch
from iou import demo_iou
from nms import demo_nms
from anchors import demo_anchors
from detection_head import demo_detection_head, demo_detection_loss


def main():
    print("=" * 60)
    print("目标检测核心组件演示")
    print("=" * 60)

    print("\n" + "#" * 60)
    print("# 第一部分：IoU 计算")
    print("#" * 60)
    demo_iou()

    print("\n" + "#" * 60)
    print("# 第二部分：NMS 非极大值抑制")
    print("#" * 60)
    demo_nms()

    print("\n" + "#" * 60)
    print("# 第三部分：Anchor 机制")
    print("#" * 60)
    demo_anchors()

    print("\n" + "#" * 60)
    print("# 第四部分：简化检测头")
    print("#" * 60)
    demo_detection_head()
    demo_detection_loss()

    print("\n" + "=" * 60)
    print("所有演示完成！")
    print("=" * 60)


if __name__ == "__main__":
    main()