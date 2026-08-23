import torch
from torch.optim.lr_scheduler import _LRScheduler


class WarmupScheduler(_LRScheduler):
    """
    学习率预热调度器

    前 warmup_steps 步线性增加学习率，之后保持不变
    """

    def __init__(self, optimizer, warmup_steps, max_lr=1.0, last_epoch=-1):
        self.warmup_steps = warmup_steps
        self.max_lr = max_lr
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        if self.last_epoch < self.warmup_steps:
            scale = self.last_epoch / max(1, self.warmup_steps)
        else:
            scale = 1.0
        return [base_lr * scale * self.max_lr for base_lr in self.base_lrs]


class CosineAnnealingWithWarmup(_LRScheduler):
    """
    带预热的余弦退火调度器

    预热阶段线性增加，之后余弦退火
    """

    def __init__(self, optimizer, warmup_steps, total_steps, max_lr=1.0, min_lr=0.0, last_epoch=-1):
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self.max_lr = max_lr
        self.min_lr = min_lr
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        if self.last_epoch < self.warmup_steps:
            scale = self.last_epoch / max(1, self.warmup_steps)
        else:
            progress = (self.last_epoch - self.warmup_steps) / max(1, self.total_steps - self.warmup_steps)
            import math
            scale = self.min_lr + 0.5 * (self.max_lr - self.min_lr) * (1 + math.cos(math.pi * progress))
        return [base_lr * scale for base_lr in self.base_lrs]


def demo_schedulers():
    """演示各种学习率调度器"""
    torch.manual_seed(42)

    model = torch.nn.Linear(10, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

    print("=" * 60)
    print("学习率调度器演示")
    print("=" * 60)

    total_epochs = 50
    warmup_epochs = 5

    # 预热 + 余弦退火
    scheduler = CosineAnnealingWithWarmup(
        optimizer, warmup_steps=warmup_epochs, total_steps=total_epochs
    )

    lrs = []
    for epoch in range(total_epochs):
        scheduler.step()
        current_lr = optimizer.param_groups[0]["lr"]
        lrs.append(current_lr)
        if epoch % 10 == 0 or epoch == total_epochs - 1:
            print(f"  Epoch {epoch:2d}: lr = {current_lr:.6f}")

    print(f"\n  学习率变化范围: [{min(lrs):.6f}, {max(lrs):.6f}]")

    # PyTorch 内置调度器对比
    print("\nPyTorch 内置调度器:")
    for sched_name in ["StepLR", "CosineAnnealingLR", "ExponentialLR"]:
        model2 = torch.nn.Linear(10, 2)
        opt2 = torch.optim.SGD(model2.parameters(), lr=0.1)

        if sched_name == "StepLR":
            sched = torch.optim.lr_scheduler.StepLR(opt2, step_size=15, gamma=0.5)
        elif sched_name == "CosineAnnealingLR":
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=50)
        else:
            sched = torch.optim.lr_scheduler.ExponentialLR(opt2, gamma=0.95)

        lrs2 = []
        for _ in range(50):
            sched.step()
            lrs2.append(opt2.param_groups[0]["lr"])

        print(f"  {sched_name}: lr 从 {lrs2[0]:.4f} 到 {lrs2[-1]:.6f}")


if __name__ == "__main__":
    demo_schedulers()