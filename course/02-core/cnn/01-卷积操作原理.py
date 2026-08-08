"""
01-卷积操作原理.py
==================
本脚本演示：
1. 单通道卷积的手动实现与 nn.Conv2d 对比
2. 步长、填充、空洞对输出尺寸的影响
3. 多通道卷积与特征图可视化
4. 池化层（MaxPool / AvgPool / AdaptiveAvgPool）
5. 感受野计算函数
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# 一、手动卷积 vs nn.Conv2d
# ============================================================
def manual_conv2d(x, kernel):
    """
    手动实现单通道卷积（无 padding, stride=1）
    x: (H, W)
    kernel: (kH, kW)
    返回: (H-kH+1, W-kW+1)
    """
    H, W = x.shape
    kH, kW = kernel.shape
    out_h, out_w = H - kH + 1, W - kW + 1
    out = torch.zeros(out_h, out_w)
    for i in range(out_h):
        for j in range(out_w):
            patch = x[i:i + kH, j:j + kW]
            out[i, j] = (patch * kernel).sum()
    return out


def manual_vs_nn_conv():
    print("=" * 60)
    print("一、手动卷积 vs nn.Conv2d")
    print("=" * 60)
    x = torch.tensor([[1., 2., 3., 0.],
                      [0., 1., 2., 3.],
                      [3., 0., 1., 2.],
                      [2., 3., 0., 1.]])
    # Sobel 水平边缘核
    kernel = torch.tensor([[-1., 0., 1.],
                           [-1., 0., 1.],
                           [-1., 0., 1.]])

    # 手动
    out_manual = manual_conv2d(x, kernel)
    print(f"手动卷积输出:\n{out_manual}")

    # nn.Conv2d（输入需 4D: N,C,H,W）
    conv = nn.Conv2d(1, 1, kernel_size=3, stride=1, padding=0, bias=False)
    with torch.no_grad():
        conv.weight.copy_(kernel.view(1, 1, 3, 3))
    out_nn = conv(x.view(1, 1, 4, 4)).squeeze()
    print(f"nn.Conv2d 输出:\n{out_nn}")
    print(f"两者最大差异: {(out_manual - out_nn).abs().max().item():.2e}")


# ============================================================
# 二、步长、填充、空洞的影响
# ============================================================
def stride_padding_dilation():
    print("\n" + "=" * 60)
    print("二、步长 / 填充 / 空洞 对输出尺寸的影响")
    print("=" * 60)
    x = torch.randn(1, 1, 7, 7)

    configs = [
        {"kernel_size": 3, "stride": 1, "padding": 0, "dilation": 1},
        {"kernel_size": 3, "stride": 1, "padding": 1, "dilation": 1},  # 同尺寸
        {"kernel_size": 3, "stride": 2, "padding": 1, "dilation": 1},  # 下采样
        {"kernel_size": 3, "stride": 1, "padding": 0, "dilation": 2},  # 空洞扩大感受野
    ]
    for cfg in configs:
        conv = nn.Conv2d(1, 1, bias=False, **cfg)
        out = conv(x)
        # 公式: floor((W + 2p - d*(k-1) - 1)/s) + 1
        w_in = 7
        k = cfg["kernel_size"]; s = cfg["stride"]
        p = cfg["padding"]; d = cfg["dilation"]
        expect = (w_in + 2 * p - d * (k - 1) - 1) // s + 1
        print(f"k={k}, s={s}, p={p}, d={d} -> 输出 {tuple(out.shape[2:])}, "
              f"公式期望 {expect}")


# ============================================================
# 三、多通道卷积
# ============================================================
def multichannel_conv():
    print("\n" + "=" * 60)
    print("三、多通道卷积：RGB 输入 -> 多通道输出")
    print("=" * 60)
    # 模拟一张 8×8 RGB 图像
    x = torch.randn(1, 3, 8, 8)
    # 3 通道输入 → 8 通道输出，3×3 卷积，padding=1 保持尺寸
    conv = nn.Conv2d(3, 8, kernel_size=3, stride=1, padding=1)
    out = conv(x)
    print(f"输入 shape:  {tuple(x.shape)}")
    print(f"输出 shape:  {tuple(out.shape)}")
    print(f"卷积核 shape: {tuple(conv.weight.shape)}  (C_out, C_in, kH, kW)")
    print(f"参数量: {sum(p.numel() for p in conv.parameters())}  "
          f"= 8*3*3*3 + 8(bias)")


# ============================================================
# 四、池化层
# ============================================================
def pooling_demo():
    print("\n" + "=" * 60)
    print("四、池化层：MaxPool / AvgPool / AdaptiveAvgPool")
    print("=" * 60)
    x = torch.tensor([[[[1., 2., 3., 4.],
                        [5., 6., 7., 8.],
                        [9., 10., 11., 12.],
                        [13., 14., 15., 16.]]]])  # (1,1,4,4)

    max_pool = nn.MaxPool2d(kernel_size=2, stride=2)
    avg_pool = nn.AvgPool2d(kernel_size=2, stride=2)
    adaptive_pool = nn.AdaptiveAvgPool2d(output_size=1)  # 全局平均池化

    print(f"输入:\n{x.view(4, 4)}")
    print(f"MaxPool2d(2,2):\n{max_pool(x).view(2, 2)}")
    print(f"AvgPool2d(2,2):\n{avg_pool(x).view(2, 2)}")
    print(f"AdaptiveAvgPool2d(1) (GAP): {adaptive_pool(x).view(-1).tolist()}")


# ============================================================
# 五、感受野计算
# ============================================================
def compute_receptive_field(layers):
    """
    计算堆叠多层卷积后的感受野
    layers: [(k1, s1), (k2, s2), ...]
    返回: (感受野, 跳步)
    """
    rf = 1
    jump = 1
    for k, s in layers:
        rf = rf + (k - 1) * jump
        jump = jump * s
    return rf, jump


def receptive_field_demo():
    print("\n" + "=" * 60)
    print("五、感受野计算")
    print("=" * 60)

    # 3 个 3×3 卷积（stride=1）等效 1 个 7×7
    layers1 = [(3, 1), (3, 1), (3, 1)]
    rf1, j1 = compute_receptive_field(layers1)
    print(f"3 层 3×3 (s=1): 感受野={rf1}, 跳步={j1}")

    # 1 个 7×7
    layers2 = [(7, 1)]
    rf2, j2 = compute_receptive_field(layers2)
    print(f"1 层 7×7 (s=1): 感受野={rf2}, 跳步={j2}")
    print("→ 两者感受野相同（7），但 3×3 堆叠参数更少、更深")

    # 含下采样的 VGG 风格
    layers3 = [(3, 1), (3, 1), (2, 2), (3, 1), (3, 1), (2, 2)]
    rf3, j3 = compute_receptive_field(layers3)
    print(f"VGG 风格 (3,3,2,3,3,2): 感受野={rf3}, 跳步={j3}")


# ============================================================
# 六、小卷积网络在合成图像上演示
# ============================================================
class TinyCNN(nn.Module):
    """一个微型 CNN：演示 Conv + Pool 堆叠"""

    def __init__(self, in_ch=1, num_classes=2):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_ch, 8, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),                 # 16×16 -> 8×8
            nn.Conv2d(8, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),                 # 8×8 -> 4×4
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),         # 全局平均池化 -> 1×1
            nn.Flatten(),
            nn.Linear(16, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


def tiny_cnn_demo():
    print("\n" + "=" * 60)
    print("六、微型 CNN 在合成数据上跑前向")
    print("=" * 60)
    torch.manual_seed(0)
    # 合成"图像"：16×16 的随机图，标签由左半 vs 右半的均值差决定
    X = torch.randn(8, 1, 16, 16)
    y = (X[:, :, :, :8].mean(dim=(1, 2, 3)) >
         X[:, :, :, 8:].mean(dim=(1, 2, 3))).long()

    model = TinyCNN(1, 2)
    out = model(X)
    print(f"输入: {tuple(X.shape)}")
    print(f"输出: {tuple(out.shape)}")
    print(f"预测类别: {out.argmax(dim=1).tolist()}")
    print(f"真实类别: {y.tolist()}")
    print(f"参数量: {sum(p.numel() for p in model.parameters())}")


if __name__ == "__main__":
    manual_vs_nn_conv()
    stride_padding_dilation()
    multichannel_conv()
    pooling_demo()
    receptive_field_demo()
    tiny_cnn_demo()
    print("\n全部演示完成。")
