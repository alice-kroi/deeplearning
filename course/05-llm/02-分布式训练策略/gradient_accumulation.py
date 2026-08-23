import torch
import torch.nn as nn


def run_gradient_accumulation_demo():
    print("=" * 60)
    print("梯度累积演示")
    print("=" * 60)

    torch.manual_seed(42)
    model = nn.Sequential(nn.Linear(10, 32), nn.ReLU(), nn.Linear(32, 3))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)

    small_batch = 4
    target_batch = 16
    accum_steps = target_batch // small_batch

    x_all = torch.randn(target_batch, 10)
    y_all = torch.randint(0, 3, (target_batch,))

    print(f"模拟: small_batch={small_batch}, accum_steps={accum_steps}, target_batch={target_batch}")

    for step in range(5):
        optimizer.zero_grad()
        accumulated_loss = 0.0
        for i in range(accum_steps):
            start = i * small_batch
            end = start + small_batch
            x_batch = x_all[start:end]
            y_batch = y_all[start:end]
            logits = model(x_batch)
            loss = nn.CrossEntropyLoss()(logits, y_batch)
            (loss / accum_steps).backward()
            accumulated_loss += loss.item()
        optimizer.step()
        print(f"  Step {step}: accumulated_loss={accumulated_loss:.4f}")

    print("\n梯度累积核心思想：")
    print("  1. 显存不够时，用小 batch 多步累积梯度")
    print("  2. 等效于大 batch: 累积 N 步后统一 optimizer.step()")
    print("  3. 损失需除以累积步数")
    print("  4. 支持动态调整 batch size")


if __name__ == "__main__":
    run_gradient_accumulation_demo()