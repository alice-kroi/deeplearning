import torch
import torch.nn as nn


def demo_gradient_accumulation():
    """
    演示梯度累加技术

    通过多个小 batch 累积梯度，等效于大 batch 训练
    """
    print("=" * 60)
    print("梯度累加演示")
    print("=" * 60)

    torch.manual_seed(42)

    model = nn.Sequential(
        nn.Linear(10, 32),
        nn.ReLU(),
        nn.Linear(32, 2),
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    criterion = nn.CrossEntropyLoss()

    # 生成数据
    X = torch.randn(100, 10)
    y = torch.randint(0, 2, (100,))

    # 方式1: 标准 batch 训练（batch_size=8）
    print("\n1. 标准训练 (batch_size=8):")
    model.zero_grad()
    for i in range(0, 32, 8):
        xb = X[i:i+8]
        yb = y[i:i+8]
        logits = model(xb)
        loss = criterion(logits, yb)
        loss.backward()
        optimizer.step()
        model.zero_grad()

    # 方式2: 梯度累加（等效 batch_size=32）
    print("\n2. 梯度累加 (等效 batch_size=32):")
    model.zero_grad()
    accum_steps = 4
    for i in range(0, 32, 8):
        xb = X[i:i+8]
        yb = y[i:i+8]
        logits = model(xb)
        loss = criterion(logits, yb)
        (loss / accum_steps).backward()

        if (i // 8 + 1) % accum_steps == 0:
            optimizer.step()
            model.zero_grad()

    print("   梯度累加训练完成")
    print("   效果: 用小 batch 模拟大 batch 的训练效果")


def demo_gradient_accumulation_with_amp():
    """梯度累加 + 混合精度联合演示"""
    print("\n" + "=" * 60)
    print("梯度累加 + AMP 联合演示")
    print("=" * 60)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n  设备: {device}")

    model = nn.Sequential(
        nn.Linear(10, 64),
        nn.ReLU(),
        nn.Linear(64, 2),
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    criterion = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler(device) if device == "cuda" else None

    X = torch.randn(100, 10).to(device)
    y = torch.randint(0, 2, (100,)).to(device)

    accum_steps = 4
    mini_batch_size = 8

    print(f"\n  配置:")
    print(f"    累积步数: {accum_steps}")
    print(f"    小 batch 大小: {mini_batch_size}")
    print(f"    等效 batch 大小: {accum_steps * mini_batch_size}")

    print(f"\n  训练过程:")
    for step in range(accum_steps):
        start = step * mini_batch_size
        end = start + mini_batch_size
        xb = X[start:end]
        yb = y[start:end]

        with torch.autocast(device_type=device, dtype=torch.float16):
            logits = model(xb)
            loss = criterion(logits, yb)

        scaled_loss = loss / accum_steps

        if scaler:
            scaler.scale(scaled_loss).backward()
        else:
            scaled_loss.backward()

        print(f"    小步 {step+1}: loss={loss.item():.4f}")

    if scaler:
        scaler.step(optimizer)
        scaler.update()
    else:
        optimizer.step()
    optimizer.zero_grad()

    print(f"\n  参数已更新，梯度已清零")


if __name__ == "__main__":
    demo_gradient_accumulation()
    demo_gradient_accumulation_with_amp()