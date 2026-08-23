import torch
import torch.nn.functional as F


def clip_loss(logits):
    labels = torch.arange(logits.size(0), device=logits.device)
    loss_i2t = F.cross_entropy(logits, labels)
    loss_t2i = F.cross_entropy(logits.t(), labels)
    return (loss_i2t + loss_t2i) / 2


def info_nce_loss(similarity_matrix, temperature=0.07):
    logits = similarity_matrix / temperature
    labels = torch.arange(logits.size(0), device=logits.device)
    loss_i2t = F.cross_entropy(logits, labels)
    loss_t2i = F.cross_entropy(logits.t(), labels)
    return (loss_i2t + loss_t2i) / 2


if __name__ == "__main__":
    print("=== 对比损失演示 ===")
    B = 4
    logits = torch.randn(B, B) * 5
    labels = torch.arange(B)
    loss = clip_loss(logits)
    print(f"相似度矩阵:\n{logits}")
    print(f"CLIP 损失: {loss.item():.4f}")

    sim_matrix = torch.randn(B, B)
    infonce = info_nce_loss(sim_matrix, temperature=0.1)
    print(f"InfoNCE 损失 (T=0.1): {infonce.item():.4f}")