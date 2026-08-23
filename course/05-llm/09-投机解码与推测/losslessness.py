import torch
import torch.nn.functional as F


def verify_losslessness(target_logits, draft_logits, draft_tokens, threshold=0.01):
    target_probs = F.softmax(target_logits[:, -1, :], dim=-1)
    draft_probs = F.softmax(draft_logits[:, -1, :], dim=-1)
    tp = target_probs[0, draft_tokens.item()].item()
    dp = draft_probs[0, draft_tokens.item()].item()
    return tp / max(dp, 1e-10) >= 1 - threshold


def run_losslessness():
    print("=" * 60)
    print("无损性验证演示")
    print("=" * 60)
    torch.manual_seed(42)
    t = torch.randn(1, 1, 100)
    d = torch.randn(1, 1, 100)
    tok = torch.tensor([5])
    r = verify_losslessness(t, d, tok)
    print(f"验证结果: {'通过' if r else '未通过'}")
    print("无损验证: 确保加速不降低生成质量")


if __name__ == "__main__":
    run_losslessness()