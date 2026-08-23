import torch
import torch.nn.functional as F


def compute_logprob(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    log_probs = F.log_softmax(logits, dim=-1)
    target_log_probs = log_probs.gather(-1, target.unsqueeze(-1)).squeeze(-1)
    return target_log_probs.sum(dim=-1)


def run_logprob_demo():
    print("=" * 60)
    print("响应 LogProb 计算演示")
    print("=" * 60)

    torch.manual_seed(42)
    logits = torch.randn(4, 8, 500)
    target = torch.randint(0, 500, (4, 8))

    logprob = compute_logprob(logits, target)
    print(f"LogProbs 形状: {logprob.shape}")
    print(f"每条序列的对数概率和: {logprob.tolist()}")
    print(f"均值: {logprob.mean().item():.4f}")
    print("\nLogProb: 序列联合对数概率，衡量模型生成该序列的可能性")


if __name__ == "__main__":
    run_logprob_demo()