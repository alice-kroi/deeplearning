import torch
import torch.nn as nn


def manual_conv2d(input_tensor, weight, bias=None, stride=1, padding=0, dilation=1):
    """
    手动实现的 2D 卷积（互相关）

    参数:
        input_tensor: 输入 (N, C_in, H, W)
        weight: 卷积核 (C_out, C_in, kH, kW)
        bias: 偏置 (C_out,)，可选
        stride: 步长，可以是 int 或 tuple (sH, sW)
        padding: 填充，可以是 int 或 tuple (pH, pW)
        dilation: 空洞，可以是 int 或 tuple (dH, dW)

    返回:
        输出张量 (N, C_out, H_out, W_out)
    """
    if isinstance(stride, int):
        stride = (stride, stride)
    if isinstance(padding, int):
        padding = (padding, padding)
    if isinstance(dilation, int):
        dilation = (dilation, dilation)

    N, C_in, H, W = input_tensor.shape
    C_out, _, kH, kW = weight.shape

    sH, sW = stride
    pH, pW = padding
    dH, dW = dilation

    # 计算输出尺寸
    H_out = (H + 2 * pH - dH * (kH - 1) - 1) // sH + 1
    W_out = (W + 2 * pW - dW * (kW - 1) - 1) // sW + 1

    # 应用 padding
    if pH > 0 or pW > 0:
        input_tensor = torch.nn.functional.pad(input_tensor, [pW, pW, pH, pH])

    # 初始化输出
    output = torch.zeros(N, C_out, H_out, W_out)

    # 执行卷积（互相关）
    for n in range(N):
        for co in range(C_out):
            for oh in range(H_out):
                for ow in range(W_out):
                    h_start = oh * sH
                    w_start = ow * sW
                    receptive_region = input_tensor[
                        n, :,
                        h_start:h_start + dH * kH:dH,
                        w_start:w_start + dW * kW:dW,
                    ]
                    output[n, co, oh, ow] = (receptive_region * weight[co]).sum()

    if bias is not None:
        output += bias.view(1, -1, 1, 1)

    return output


def demo_manual_conv():
    """演示手动卷积与 nn.Conv2d 的对比"""
    print("=" * 60)
    print("手动 Conv2d 实现")
    print("=" * 60)

    # 单通道卷积演示
    x = torch.tensor([[[[1., 2., 3., 0.],
                        [0., 1., 2., 3.],
                        [3., 0., 1., 2.],
                        [2., 3., 0., 1.]]]])

    kernel = torch.tensor([[[[-1., 0., 1.],
                             [-1., 0., 1.],
                             [-1., 0., 1.]]]])

    # 手动实现
    out_manual = manual_conv2d(x, kernel, stride=1, padding=0)
    print(f"\n1. 手动卷积 (单通道, 3×3, stride=1, padding=0):")
    print(f"   输入: {x.shape}")
    print(f"   输出: {out_manual.shape}")
    print(f"   输出值:\n{out_manual.squeeze()}")

    # PyTorch 实现对比
    conv = nn.Conv2d(1, 1, kernel_size=3, stride=1, padding=0, bias=False)
    with torch.no_grad():
        conv.weight.copy_(kernel)
    out_pytorch = conv(x)

    diff = (out_manual - out_pytorch).abs().max().item()
    print(f"\n   PyTorch Conv2d 输出:\n{out_pytorch.squeeze()}")
    print(f"   最大差异: {diff:.8f}")

    # 多通道卷积
    print("\n2. 多通道卷积演示:")
    x_multi = torch.randn(2, 3, 8, 8)
    conv_multi = nn.Conv2d(3, 4, kernel_size=3, stride=1, padding=1)
    weight = conv_multi.weight.data
    bias = conv_multi.bias.data

    out_manual_multi = manual_conv2d(x_multi, weight, bias, stride=1, padding=1)
    out_pytorch_multi = conv_multi(x_multi)

    diff_multi = (out_manual_multi - out_pytorch_multi).abs().max().item()
    print(f"   输入: {x_multi.shape}")
    print(f"   输出: {out_manual_multi.shape}")
    print(f"   最大差异: {diff_multi:.8f}")

    # stride 和 padding 效果
    print("\n3. 不同 stride 和 padding 效果:")
    for s, p in [(1, 0), (2, 0), (1, 1), (2, 1)]:
        x_test = torch.randn(1, 1, 6, 6)
        out = manual_conv2d(x_test, torch.randn(1, 1, 3, 3), stride=s, padding=p)
        print(f"   stride={s}, padding={p}: 输出形状 {out.shape}")


if __name__ == "__main__":
    demo_manual_conv()