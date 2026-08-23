import torch
import torch.nn.functional as F


def mse_loss(y_pred, y_true):
    """均方误差损失 (MSE): (1/n) * Σ(y_pred - y_true)²"""
    return ((y_pred - y_true) ** 2).mean()


def mae_loss(y_pred, y_true):
    """平均绝对误差损失 (MAE): (1/n) * Σ|y_pred - y_true|"""
    return (y_pred - y_true).abs().mean()


def cross_entropy_loss(logits, targets):
    """
    交叉熵损失

    参数:
        logits: 模型输出 (batch_size, num_classes)，未经 softmax
        targets: 类别标签 (batch_size,)，整数形式
    """
    return F.cross_entropy(logits, targets)


def cross_entropy_manual(logits, targets):
    """
    手动实现的交叉熵（含数值稳定处理）

    使用 log-sum-exp 技巧避免数值溢出
    """
    max_logits = logits.max(dim=1, keepdim=True)[0]
    logits_shifted = logits - max_logits
    log_sum_exp = torch.log(torch.exp(logits_shifted).sum(dim=1))
    log_probs = logits_shifted - log_sum_exp.unsqueeze(1)

    nll = -log_probs[torch.arange(logits.size(0)), targets].mean()
    return nll


def focal_loss(logits, targets, gamma=2.0, alpha=None):
    """
    Focal Loss: -α(1-p_t)^γ * log(p_t)

    对易分的样本降权，解决类别不平衡问题

    参数:
        logits: 模型输出 (batch_size, num_classes)
        targets: 类别标签 (batch_size,)
        gamma: 聚焦参数，γ 越大对易分样本降权越强
        alpha: 类别权重，可为标量或 (num_classes,) 张量
    """
    ce_loss = F.cross_entropy(logits, targets, reduction="none")
    pt = torch.exp(-ce_loss)
    focal_weight = (1 - pt) ** gamma

    if alpha is not None:
        if isinstance(alpha, (int, float)):
            alpha = torch.tensor(alpha)
        alpha_factor = alpha[targets] if alpha.dim() == 1 else alpha
        focal_weight = focal_weight * alpha_factor

    return (focal_weight * ce_loss).mean()


def triplet_loss(anchor, positive, negative, margin=1.0):
    """
    Triplet Loss: max(0, d(a,p) - d(a,n) + margin)

    拉近正样本对的距离，推远负样本对的距离

    参数:
        anchor: 锚点特征 (batch_size, embed_dim)
        positive: 正样本特征 (batch_size, embed_dim)
        negative: 负样本特征 (batch_size, embed_dim)
        margin: 间隔参数
    """
    pos_dist = torch.norm(anchor - positive, p=2, dim=1)
    neg_dist = torch.norm(anchor - negative, p=2, dim=1)
    loss = torch.clamp(pos_dist - neg_dist + margin, min=0.0)
    return loss.mean()


def demo_losses():
    """演示各种损失函数的计算"""
    torch.manual_seed(42)

    print("=" * 60)
    print("损失函数演示")
    print("=" * 60)

    # MSE
    y_pred = torch.randn(5, 1)
    y_true = torch.randn(5, 1)
    print(f"\n1. MSE 损失: {mse_loss(y_pred, y_true):.6f}")

    # 交叉熵
    logits = torch.randn(4, 3)
    targets = torch.tensor([0, 2, 1, 1])
    ce = cross_entropy_loss(logits, targets)
    ce_manual = cross_entropy_manual(logits, targets)
    print(f"\n2. 交叉熵损失:")
    print(f"   PyTorch 实现: {ce.item():.6f}")
    print(f"   手动实现:   {ce_manual.item():.6f}")
    print(f"   差异:       {(ce - ce_manual).abs().item():.8f}")

    # Focal Loss
    fl = focal_loss(logits, targets, gamma=2.0)
    print(f"\n3. Focal Loss (γ=2.0): {fl.item():.6f}")

    # Triplet Loss
    anchor = torch.randn(8, 64)
    positive = anchor + torch.randn(8, 64) * 0.1
    negative = torch.randn(8, 64)
    tl = triplet_loss(anchor, positive, negative, margin=1.0)
    print(f"\n4. Triplet Loss (margin=1.0): {tl.item():.6f}")


def demo_numerical_stability():
    """演示交叉熵的数值稳定性问题"""
    print("\n" + "=" * 60)
    print("数值稳定性演示")
    print("=" * 60)

    # 容易导致溢出的 logits
    logits = torch.tensor([[1000.0, 1000.0, 1000.0],
                           [-1000.0, -1000.0, -1000.0]])
    targets = torch.tensor([0, 1])

    # PyTorch 的稳定实现
    loss_stable = F.cross_entropy(logits, targets)
    print(f"\nPyTorch cross_entropy (logits 含 ±1000):")
    print(f"  损失: {loss_stable.item():.6f}")

    # 不稳定的手动实现
    try:
        softmax_vals = torch.softmax(logits, dim=1)
        log_vals = torch.log(softmax_vals)
        print(f"\n  softmax 输出: {softmax_vals}")
        print(f"  log(softmax) 输出: {log_vals}")
    except Exception as e:
        print(f"\n  不稳定实现出错: {e}")

    # 稳定的手动实现
    loss_manual = cross_entropy_manual(logits, targets)
    print(f"\n稳定的手动实现: {loss_manual.item():.6f}")


if __name__ == "__main__":
    demo_losses()
    demo_numerical_stability()