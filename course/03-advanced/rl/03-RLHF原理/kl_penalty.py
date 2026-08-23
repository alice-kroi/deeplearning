import torch
import torch.nn.functional as F


def compute_kl_penalty(log_probs_current, log_probs_reference):
    ratio = log_probs_current - log_probs_reference
    kl = ratio.mean()
    return kl


if __name__ == "__main__":
    print("=== KL 惩罚演示 ===")
    vocab_size = 32
    log_probs_current = torch.randn(2, 10, vocab_size)
    log_probs_reference = torch.randn(2, 10, vocab_size)
    kl = compute_kl_penalty(log_probs_current, log_probs_reference)
    print(f"KL 散度近似: {kl.item():.4f}")

    log_pi = F.log_softmax(log_probs_current, dim=-1)
    log_pi_ref = F.log_softmax(log_probs_reference, dim=-1)
    kl_exact = (log_pi.exp() * (log_pi - log_pi_ref)).sum(dim=-1).mean()
    print(f"精确 KL 散度: {kl_exact.item():.4f}")