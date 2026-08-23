import torch
import os


def save_checkpoint(model, optimizer, scheduler, epoch, loss, filepath="checkpoint.pt"):
    """
    保存训练 checkpoint

    保存内容:
        - model_state: 模型参数
        - optimizer_state: 优化器状态
        - scheduler_state: 调度器状态
        - epoch: 当前轮次
        - loss: 当前损失
    """
    checkpoint = {
        "epoch": epoch,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict() if scheduler else None,
        "loss": loss,
    }
    torch.save(checkpoint, filepath)
    print(f"Checkpoint 已保存到: {filepath}")


def load_checkpoint(filepath, model, optimizer=None, scheduler=None, device="cpu"):
    """
    加载 checkpoint 恢复训练

    返回:
        epoch, loss
    """
    checkpoint = torch.load(filepath, map_location=device, weights_only=False)

    model.load_state_dict(checkpoint["model_state"])

    if optimizer and "optimizer_state" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state"])

    if scheduler and checkpoint.get("scheduler_state"):
        scheduler.load_state_dict(checkpoint["scheduler_state"])

    epoch = checkpoint["epoch"]
    loss = checkpoint["loss"]
    print(f"Checkpoint 已加载: epoch={epoch}, loss={loss:.4f}")

    return epoch, loss


def save_best_model(model, filepath="best_model.pt"):
    """
    仅保存模型参数（用于推理）
    """
    torch.save(model.state_dict(), filepath)
    print(f"最佳模型已保存到: {filepath}")


def load_best_model(model, filepath="best_model.pt", device="cpu"):
    """
    加载最佳模型参数
    """
    model.load_state_dict(torch.load(filepath, map_location=device, weights_only=False))
    print(f"最佳模型已加载从: {filepath}")


def demo_checkpoint():
    """演示 checkpoint 的保存与加载"""
    print("=" * 60)
    print("Checkpoint 保存与加载")
    print("=" * 60)

    # 创建模型和优化器
    model = torch.nn.Sequential(
        torch.nn.Linear(10, 32),
        torch.nn.ReLU(),
        torch.nn.Linear(32, 2),
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

    # 模拟训练若干步
    print("\n1. 模拟训练并保存 checkpoint...")
    for epoch in range(5):
        x = torch.randn(8, 10)
        y = torch.randint(0, 2, (8,))
        logits = model(x)
        loss = torch.nn.CrossEntropyLoss()(logits, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()

        if (epoch + 1) % 3 == 0:
            save_checkpoint(model, optimizer, scheduler, epoch + 1, loss.item(), "temp_checkpoint.pt")

    # 加载 checkpoint 恢复
    print("\n2. 加载 checkpoint 恢复训练...")
    loaded_epoch, loaded_loss = load_checkpoint("temp_checkpoint.pt", model, optimizer, scheduler)

    # 继续训练
    print(f"\n3. 从 epoch {loaded_epoch} 继续训练...")
    for epoch in range(loaded_epoch, loaded_epoch + 3):
        x = torch.randn(8, 10)
        y = torch.randint(0, 2, (8,))
        logits = model(x)
        loss = torch.nn.CrossEntropyLoss()(logits, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
        print(f"   Epoch {epoch+1}: loss={loss.item():.4f}")

    # 清理
    if os.path.exists("temp_checkpoint.pt"):
        os.remove("temp_checkpoint.pt")
        print("\n4. 清理临时文件完成")


if __name__ == "__main__":
    demo_checkpoint()