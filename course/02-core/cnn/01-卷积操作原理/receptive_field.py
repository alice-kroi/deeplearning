import torch


def compute_receptive_field(layers):
    """
    计算感受野

    参数:
        layers: 每层配置列表 [(kernel_size, stride, padding), ...]

    返回:
        rf: 最终感受野大小
        jump: 最终跳步（相邻输出像素在输入上的距离）
    """
    rf = 1
    jump = 1
    for k, s, p in layers:
        rf = rf + (k - 1) * jump
        jump = jump * s
    return rf, jump


def compute_rf_per_layer(layers):
    """
    计算每一层的感受野

    参数:
        layers: 每层配置列表 [(kernel_size, stride, padding), ...]

    返回:
        每层的感受野和跳步列表
    """
    results = []
    rf = 1
    jump = 1
    results.append((0, rf, jump))

    for i, (k, s, p) in enumerate(layers, start=1):
        rf = rf + (k - 1) * jump
        jump = jump * s
        results.append((i, rf, jump))

    return results


def output_size(input_size, kernel_size, stride, padding, dilation=1):
    """
    计算输出尺寸

    参数:
        input_size: 输入尺寸
        kernel_size: 卷积核大小
        stride: 步长
        padding: 填充
        dilation: 空洞率

    返回:
        输出尺寸
    """
    return (input_size + 2 * padding - dilation * (kernel_size - 1) - 1) // stride + 1


def count_params(in_channels, out_channels, kernel_size, bias=True):
    """
    计算卷积层参数量
    """
    params = out_channels * in_channels * kernel_size * kernel_size
    if bias:
        params += out_channels
    return params


def compute_flops(in_channels, out_channels, kernel_size, H, W):
    """
    计算卷积层 FLOPs（每输出像素一次乘加）
    """
    return out_channels * in_channels * kernel_size * kernel_size * H * W


def demo_receptive_field():
    """演示感受野计算"""
    print("=" * 60)
    print("感受野计算演示")
    print("=" * 60)

    # 示例1: 3层 3×3 卷积 (stride=1)
    print("\n1. 3层 3×3 卷积 (stride=1, padding=1):")
    layers1 = [(3, 1, 1), (3, 1, 1), (3, 1, 1)]
    results1 = compute_rf_per_layer(layers1)
    print(f"  层号 | 感受野 | 跳步")
    print(f"  ---- | ------ | ----")
    for layer, rf, jump in results1:
        print(f"  {layer:4d} | {rf:6d} | {jump:4d}")

    # 示例2: 带池化的网络
    print("\n2. 带池化的网络:")
    layers2 = [
        (3, 1, 1),  # conv1
        (2, 2, 0),  # maxpool
        (3, 1, 1),  # conv2
        (2, 2, 0),  # maxpool
        (3, 1, 1),  # conv3
    ]
    results2 = compute_rf_per_layer(layers2)
    print(f"  层号 | 配置          | 感受野 | 跳步")
    print(f"  ---- | ------------ | ------ | ----")
    for i, (layer, rf, jump) in enumerate(results2):
        if i == 0:
            config = "输入"
        else:
            k, s, p = layers2[i - 1]
            config = f"k={k}, s={s}, p={p}"
        print(f"  {layer:4d} | {config:<12} | {rf:6d} | {jump:4d}")

    # 示例3: 对比不同配置
    print("\n3. 感受野对比:")
    configs = {
        "5×5 单层": [(5, 1, 0)],
        "3×3 两层": [(3, 1, 1), (3, 1, 1)],
        "3×3 三层": [(3, 1, 1), (3, 1, 1), (3, 1, 1)],
        "3×3 两层+pool": [(3, 1, 1), (2, 2, 0), (3, 1, 1)],
    }
    for name, layers in configs.items():
        rf, jump = compute_receptive_field(layers)
        print(f"  {name:<20}: RF={rf}, Jump={jump}")


def demo_output_sizes():
    """演示输出尺寸计算"""
    print("\n" + "=" * 60)
    print("输出尺寸计算")
    print("=" * 60)

    input_sizes = [32, 64, 224]
    configs = [
        (3, 1, 0),  # kernel=3, stride=1, padding=0
        (3, 1, 1),  # kernel=3, stride=1, padding=1
        (3, 2, 1),  # kernel=3, stride=2, padding=1
        (5, 1, 2),  # kernel=5, stride=1, padding=2
        (7, 2, 3),  # kernel=7, stride=2, padding=3
    ]

    print(f"\n  输入尺寸 | ", end="")
    for k, s, p in configs:
        print(f"k={k},s={s},p={p} | ", end="")
    print()
    print(f"  {'-'*8}|", end="")
    for _ in configs:
        print(f"-{'*'*8}|", end="")
    print()

    for inp_size in input_sizes:
        print(f"  {inp_size:8d} |", end="")
        for k, s, p in configs:
            out = output_size(inp_size, k, s, p)
            print(f" {out:6d} |", end="")
        print()


def demo_params_flops():
    """演示参数量和 FLOPs 计算"""
    print("\n" + "=" * 60)
    print("参数量与 FLOPs 计算")
    print("=" * 60)

    configs = [
        (3, 16, 3, 32, 32),   # in_ch, out_ch, k, H, W
        (16, 32, 3, 32, 32),
        (32, 64, 3, 16, 16),
        (64, 128, 3, 8, 8),
        (128, 256, 1, 4, 4),
    ]

    total_params = 0
    total_flops = 0

    print(f"\n  层号 | 输入通道 | 输出通道 | 核大小 | 输出尺寸 | 参数量 | FLOPs")
    print(f"  ---- | -------- | -------- | ------ | -------- | ------ | -----")
    for i, (in_ch, out_ch, k, H, W) in enumerate(configs, start=1):
        params = count_params(in_ch, out_ch, k)
        flops = compute_flops(in_ch, out_ch, k, H, W)
        total_params += params
        total_flops += flops
        print(f"  {i:4d} | {in_ch:8d} | {out_ch:8d} | {k:6d} | {H}×{W:<5d} | {params:6d} | {flops:8d}")

    print(f"\n  总参数量: {total_params:,}")
    print(f"  总 FLOPs: {total_flops:,}")


if __name__ == "__main__":
    demo_receptive_field()
    demo_output_sizes()
    demo_params_flops()