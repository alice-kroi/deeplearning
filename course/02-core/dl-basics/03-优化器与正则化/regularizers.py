import torch
import torch.nn as nn


class Dropout(nn.Module):
    """
    手动实现的 Dropout

    训练时随机置零部分神经元，推理时使用 p 缩放
    """

    def __init__(self, p=0.5):
        super().__init__()
        self.p = p

    def forward(self, x):
        if self.training and self.p > 0:
            mask = (torch.rand_like(x) > self.p).float()
            return x * mask / (1 - self.p)
        return x


class BatchNormManual(nn.Module):
    """
    手动实现的 BatchNorm1d

    对每个 mini-batch 的特征做归一化
    训练时使用 batch 统计量，推理时使用滑动平均
    """

    def __init__(self, num_features, eps=1e-5, momentum=0.1):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(num_features))
        self.beta = nn.Parameter(torch.zeros(num_features))
        self.register_buffer("running_mean", torch.zeros(num_features))
        self.register_buffer("running_var", torch.ones(num_features))
        self.eps = eps
        self.momentum = momentum

    def forward(self, x):
        if self.training:
            batch_mean = x.mean(dim=0)
            batch_var = x.var(dim=0, unbiased=False)

            self.running_mean = (1 - self.momentum) * self.running_mean + self.momentum * batch_mean
            self.running_var = (1 - self.momentum) * self.running_var + self.momentum * batch_var

            x_norm = (x - batch_mean) / torch.sqrt(batch_var + self.eps)
        else:
            x_norm = (x - self.running_mean) / torch.sqrt(self.running_var + self.eps)

        return self.gamma * x_norm + self.beta


class LayerNormManual(nn.Module):
    """
    手动实现的 LayerNorm

    对单个样本的特征维做归一化
    """

    def __init__(self, normalized_shape, eps=1e-5):
        super().__init__()
        if isinstance(normalized_shape, int):
            normalized_shape = (normalized_shape,)
        self.normalized_shape = normalized_shape
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(normalized_shape))
        self.beta = nn.Parameter(torch.zeros(normalized_shape))

    def forward(self, x):
        dims = tuple(range(x.dim() - len(self.normalized_shape), x.dim()))
        mean = x.mean(dim=dims, keepdim=True)
        var = x.var(dim=dims, keepdim=True, unbiased=False)
        x_norm = (x - mean) / torch.sqrt(var + self.eps)
        return self.gamma * x_norm + self.beta


def weight_decay(model, weight_decay_rate):
    """
    L2 正则化（权重衰减）

    在损失中加入 λ||θ||²
    """
    l2_reg = 0.0
    for param in model.parameters():
        l2_reg += torch.sum(param ** 2)
    return weight_decay_rate * l2_reg


def demo_regularizers():
    """演示各种正则化技术"""
    torch.manual_seed(42)

    print("=" * 60)
    print("正则化技术演示")
    print("=" * 60)

    # 1. Dropout
    print("\n1. Dropout 演示:")
    dropout = Dropout(p=0.5)
    x = torch.ones(4, 8)
    dropout.train()
    out_train = dropout(x)
    dropout.eval()
    out_eval = dropout(x)
    print(f"   训练模式: {(out_train != 0).float().sum().item()}/{out_train.numel()} 个神经元存活")
    print(f"   推理模式: {(out_eval != 0).float().sum().item()}/{out_eval.numel()} 个神经元存活")

    # 2. BatchNorm
    print("\n2. BatchNorm 演示:")
    bn = BatchNormManual(8)
    bn.train()
    x = torch.randn(16, 8) * 5 + 3
    out = bn(x)
    print(f"   输入均值: {x.mean(dim=0)[:3]}")
    print(f"   输出均值: {out.mean(dim=0)[:3]}")
    print(f"   输出方差: {out.var(dim=0, unbiased=False)[:3]}")
    print(f"   running_mean[:3]: {bn.running_mean[:3]}")

    # 3. LayerNorm
    print("\n3. LayerNorm 演示:")
    ln = LayerNormManual(8)
    x = torch.randn(4, 8) * 5 + 3
    out = ln(x)
    print(f"   输入均值: {x.mean(dim=-1)}")
    print(f"   输出均值: {out.mean(dim=-1)}")
    print(f"   输出方差: {out.var(dim=-1, unbiased=False)}")

    # 4. 权重衰减
    print("\n4. 权重衰减:")
    model = nn.Sequential(nn.Linear(10, 5), nn.ReLU(), nn.Linear(5, 2))
    l2 = weight_decay(model, 0.01)
    print(f"   L2 正则项 (λ=0.01): {l2.item():.6f}")


if __name__ == "__main__":
    demo_regularizers()