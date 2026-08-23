import torch
import torch.nn as nn


def demo_mixed_precision_cpu():
    """
    在 CPU 上演示混合精度训练的概念

    注意: CPU 上没有真正的 fp16 加速，但 autocast 可以正常工作
    """
    print("=" * 60)
    print("混合精度训练 (AMP) 演示")
    print("=" * 60)

    device = "cpu"
    model = nn.Sequential(
        nn.Linear(10, 64),
        nn.ReLU(),
        nn.Linear(64, 2),
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    criterion = nn.CrossEntropyLoss()

    x = torch.randn(32, 10).to(device)
    y = torch.randint(0, 2, (32,)).to(device)

    # 标准训练（fp32）
    print("\n1. 标准 fp32 训练:")
    for step in range(3):
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        print(f"   Step {step}: loss={loss.item():.4f}")

    # 混合精度训练
    print("\n2. 使用 torch.autocast 混合精度训练:")
    for step in range(3):
        optimizer.zero_grad()
        with torch.autocast(device_type=device, dtype=torch.float16):
            logits = model(x)
            loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        print(f"   Step {step}: loss={loss.item():.4f}")

    print("\n注意: CPU 上 autocast 主要用于教学演示，实际加速需 GPU")


def demo_grad_scaler():
    """演示 GradScaler 的使用"""
    print("\n" + "=" * 60)
    print("GradScaler 演示")
    print("=" * 60)

    if torch.cuda.is_available():
        device = "cuda"
        scaler = torch.amp.GradScaler("cuda")
        print(f"\n  GPU 可用，GradScaler 已创建")
    else:
        device = "cpu"
        print(f"\n  CPU 模式，GradScaler 不适用（仅 CUDA 需要）")
        print(f"  演示基本用法：")
        print(f"    scaler = torch.amp.GradScaler('cuda')")
        print(f"    with torch.autocast(device_type='cuda'):")
        print(f"        loss = model(x)")
        print(f"    scaler.scale(loss).backward()")
        print(f"    scaler.step(optimizer)")
        print(f"    scaler.update()")


def demo_amp_training():
    """完整的 AMP 训练流程演示"""
    print("\n" + "=" * 60)
    print("完整 AMP 训练流程")
    print("=" * 60)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n  设备: {device}")

    model = nn.Sequential(
        nn.Linear(10, 128),
        nn.ReLU(),
        nn.Linear(128, 64),
        nn.ReLU(),
        nn.Linear(64, 2),
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    criterion = nn.CrossEntropyLoss()

    scaler = torch.amp.GradScaler(device) if device == "cuda" else None

    x = torch.randn(64, 10).to(device)
    y = torch.randint(0, 2, (64,)).to(device)

    print(f"\n  开始训练 (共 10 步):")
    for step in range(10):
        optimizer.zero_grad()

        with torch.autocast(device_type=device, dtype=torch.float16):
            logits = model(x)
            loss = criterion(logits, y)

        if scaler:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        if (step + 1) % 3 == 0:
            print(f"   Step {step+1}: loss={loss.item():.4f}")

    print("\n  AMP 训练流程演示完成")


if __name__ == "__main__":
    demo_mixed_precision_cpu()
    demo_grad_scaler()
    demo_amp_training()