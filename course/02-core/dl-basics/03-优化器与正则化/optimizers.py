import torch
from torch.optim import Optimizer
from collections import defaultdict


class SGDManual(Optimizer):
    """
    手动实现的 SGD 优化器

    θ ← θ - lr * g
    """

    def __init__(self, params, lr=0.01):
        defaults = dict(lr=lr)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            lr = group["lr"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                p -= lr * p.grad


class MomentumSGD(Optimizer):
    """
    手动实现的 SGD + Momentum

    v_t = μ * v_{t-1} + g_t
    θ_t = θ_{t-1} - lr * v_t
    """

    def __init__(self, params, lr=0.01, momentum=0.9):
        defaults = dict(lr=lr, momentum=momentum)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            lr = group["lr"]
            mu = group["momentum"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if "velocity" not in state:
                    state["velocity"] = torch.zeros_like(p)
                state["velocity"] = mu * state["velocity"] + p.grad
                p -= lr * state["velocity"]


class AdamManual(Optimizer):
    """
    手动实现的 Adam 优化器

    m_t = β1 * m_{t-1} + (1-β1) * g_t
    v_t = β2 * v_{t-1} + (1-β2) * g_t²
    m̂_t = m_t / (1-β1^t), v̂_t = v_t / (1-β2^t)
    θ_t = θ_{t-1} - lr * m̂_t / (√v̂_t + ε)
    """

    def __init__(self, params, lr=0.001, betas=(0.9, 0.999), eps=1e-8):
        defaults = dict(lr=lr, betas=betas, eps=eps)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if "step" not in state:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(p)
                    state["exp_avg_sq"] = torch.zeros_like(p)

                state["step"] += 1
                t = state["step"]

                grad = p.grad
                state["exp_avg"] = beta1 * state["exp_avg"] + (1 - beta1) * grad
                state["exp_avg_sq"] = beta2 * state["exp_avg_sq"] + (1 - beta2) * grad.pow(2)

                bias_correction1 = 1 - beta1 ** t
                bias_correction2 = 1 - beta2 ** t

                step_size = lr / bias_correction1
                denom = (state["exp_avg_sq"] / bias_correction2).sqrt() + eps

                p -= step_size * state["exp_avg"] / denom


class AdamWManual(Optimizer):
    """
    手动实现的 AdamW 优化器（解耦权重衰减）

    θ_t = θ_{t-1} - lr * (m̂_t / (√v̂_t + ε) + weight_decay * θ_{t-1})
    """

    def __init__(self, params, lr=0.001, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01):
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            weight_decay = group["weight_decay"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if "step" not in state:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(p)
                    state["exp_avg_sq"] = torch.zeros_like(p)

                state["step"] += 1
                t = state["step"]

                grad = p.grad
                state["exp_avg"] = beta1 * state["exp_avg"] + (1 - beta1) * grad
                state["exp_avg_sq"] = beta2 * state["exp_avg_sq"] + (1 - beta2) * grad.pow(2)

                bias_correction1 = 1 - beta1 ** t
                bias_correction2 = 1 - beta2 ** t

                step_size = lr / bias_correction1
                denom = (state["exp_avg_sq"] / bias_correction2).sqrt() + eps

                p -= step_size * state["exp_avg"] / denom
                p -= lr * weight_decay * p


def compare_optimizers():
    """
    对比 SGD、Momentum、Adam、AdamW 的收敛速度
    """
    torch.manual_seed(42)

    X = torch.randn(200, 10)
    y = (X.sum(dim=1) > 0).long()

    optimizers = {
        "SGD": lambda p: SGDManual(p, lr=0.1),
        "Momentum": lambda p: MomentumSGD(p, lr=0.05, momentum=0.9),
        "Adam": lambda p: AdamManual(p, lr=0.01),
        "AdamW": lambda p: AdamWManual(p, lr=0.01, weight_decay=0.01),
    }

    results = {}
    for name, optim_fn in optimizers.items():
        torch.manual_seed(42)
        model = torch.nn.Sequential(
            torch.nn.Linear(10, 64),
            torch.nn.ReLU(),
            torch.nn.Linear(64, 2),
        )
        optimizer = optim_fn(model.parameters())
        criterion = torch.nn.CrossEntropyLoss()
        losses = []

        for epoch in range(100):
            optimizer.zero_grad()
            logits = model(X)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())

        results[name] = losses
        print(f"  {name:<10}: 最终损失={losses[-1]:.4f}")

    return results


if __name__ == "__main__":
    print("=" * 60)
    print("优化器对比实验")
    print("=" * 60)
    compare_optimizers()