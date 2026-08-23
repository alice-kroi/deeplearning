import torch


def generate_anchors(grid_size, strides, ratios=(1.0,), scales=(1.0,)):
    anchors = []
    for stride in strides:
        for ratio in ratios:
            for scale in scales:
                w = stride * scale * (ratio ** 0.5)
                h = stride * scale / (ratio ** 0.5)
                for y in range(grid_size):
                    for x in range(grid_size):
                        cx = (x + 0.5) * stride
                        cy = (y + 0.5) * stride
                        anchors.append([cx, cy, w, h])
    return torch.tensor(anchors)


if __name__ == "__main__":
    print("=== Anchor 生成演示 ===")
    grid_size = 4
    strides = [8]
    ratios = [0.5, 1.0, 2.0]
    scales = [1.0]
    anchors = generate_anchors(grid_size, strides, ratios, scales)
    print(f"特征图: {grid_size}x{grid_size}, 步长: {strides}")
    print(f"长宽比: {ratios}, 尺度: {scales}")
    print(f"生成的 anchor 数量: {len(anchors)}")
    print(f"每个位置的 anchor 数量: {len(ratios) * len(scales)}")
    print(f"前6个 anchor (cx, cy, w, h):")
    for i in range(min(6, len(anchors))):
        print(f"  anchor {i}: {anchors[i].tolist()}")