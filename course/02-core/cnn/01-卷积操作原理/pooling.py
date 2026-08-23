import torch
import torch.nn as nn


def manual_max_pool2d(input_tensor, kernel_size, stride=None, padding=0):
    """
    手动实现的 Max Pooling

    参数:
        input_tensor: 输入 (N, C, H, W)
        kernel_size: 池化窗口大小
        stride: 步长，默认等于 kernel_size
        padding: 填充

    返回:
        输出张量
    """
    if stride is None:
        stride = kernel_size
    if isinstance(kernel_size, int):
        kernel_size = (kernel_size, kernel_size)
    if isinstance(stride, int):
        stride = (stride, stride)
    if isinstance(padding, int):
        padding = (padding, padding)

    N, C, H, W = input_tensor.shape
    kH, kW = kernel_size
    sH, sW = stride
    pH, pW = padding

    # 应用 padding
    if pH > 0 or pW > 0:
        input_tensor = torch.nn.functional.pad(input_tensor, [pW, pW, pH, pH], value=-float("inf"))

    H_out = (H + 2 * pH - kH) // sH + 1
    W_out = (W + 2 * pW - kW) // sW + 1

    output = torch.zeros(N, C, H_out, W_out)

    for n in range(N):
        for c in range(C):
            for oh in range(H_out):
                for ow in range(W_out):
                    h_start = oh * sH
                    w_start = ow * sW
                    region = input_tensor[n, c, h_start:h_start+kH, w_start:w_start+kW]
                    output[n, c, oh, ow] = region.max()

    return output


def manual_avg_pool2d(input_tensor, kernel_size, stride=None, padding=0):
    """
    手动实现的 Average Pooling
    """
    if stride is None:
        stride = kernel_size
    if isinstance(kernel_size, int):
        kernel_size = (kernel_size, kernel_size)
    if isinstance(stride, int):
        stride = (stride, stride)
    if isinstance(padding, int):
        padding = (padding, padding)

    N, C, H, W = input_tensor.shape
    kH, kW = kernel_size
    sH, sW = stride
    pH, pW = padding

    if pH > 0 or pW > 0:
        input_tensor = torch.nn.functional.pad(input_tensor, [pW, pW, pH, pH])

    H_out = (H + 2 * pH - kH) // sH + 1
    W_out = (W + 2 * pW - kW) // sW + 1

    output = torch.zeros(N, C, H_out, W_out)

    for n in range(N):
        for c in range(C):
            for oh in range(H_out):
                for ow in range(W_out):
                    h_start = oh * sH
                    w_start = ow * sW
                    region = input_tensor[n, c, h_start:h_start+kH, w_start:w_start+kW]
                    output[n, c, oh, ow] = region.mean()

    return output


def demo_pooling():
    """演示池化操作"""
    print("=" * 60)
    print("池化操作演示")
    print("=" * 60)

    x = torch.tensor([[[[1., 3., 2., 4.],
                        [5., 6., 1., 2.],
                        [7., 2., 8., 3.],
                        [1., 0., 4., 9.]]]])

    print(f"\n输入 (1,1,4,4):\n{x.squeeze()}")

    # Max Pooling
    print("\n1. Max Pooling (kernel=2, stride=2):")
    out_max = manual_max_pool2d(x, kernel_size=2, stride=2)
    print(f"   输出形状: {out_max.shape}")
    print(f"   输出:\n{out_max.squeeze()}")

    # 与 PyTorch 对比
    pool = nn.MaxPool2d(kernel_size=2, stride=2)
    out_pt_max = pool(x)
    diff_max = (out_max - out_pt_max).abs().max().item()
    print(f"   与 PyTorch 差异: {diff_max:.8f}")

    # Average Pooling
    print("\n2. Average Pooling (kernel=2, stride=2):")
    out_avg = manual_avg_pool2d(x, kernel_size=2, stride=2)
    print(f"   输出形状: {out_avg.shape}")
    print(f"   输出:\n{out_avg.squeeze()}")

    pool_avg = nn.AvgPool2d(kernel_size=2, stride=2)
    out_pt_avg = pool_avg(x)
    diff_avg = (out_avg - out_pt_avg).abs().max().item()
    print(f"   与 PyTorch 差异: {diff_avg:.8f}")

    # 全局平均池化
    print("\n3. 全局平均池化:")
    gap = nn.AdaptiveAvgPool2d(1)
    out_gap = gap(x)
    print(f"   输出形状: {out_gap.shape}")
    print(f"   输出值: {out_gap.squeeze().item():.4f}")


if __name__ == "__main__":
    demo_pooling()