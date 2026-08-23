import torch
import torch.nn.functional as F


def greedy_decode(model, idx, max_new_tokens):
    for _ in range(max_new_tokens):
        logits = model(idx)[:, -1, :]
        next_tok = logits.argmax(dim=-1, keepdim=True)
        idx = torch.cat([idx, next_tok], dim=1)
    return idx


def temperature_sample(logits, temperature):
    if temperature == 0:
        return logits.argmax(dim=-1, keepdim=True)
    logits = logits / temperature
    probs = F.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1)


def top_k_sample(logits, k):
    vals, idx = logits.topk(k, dim=-1)
    probs = F.softmax(vals, dim=-1)
    sampled = torch.multinomial(probs, num_samples=1)
    return idx.gather(-1, sampled)


def top_p_sample(logits, p):
    sorted_logits, sorted_idx = logits.sort(dim=-1, descending=True)
    cumulative_probs = F.softmax(sorted_logits, dim=-1).cumsum(dim=-1)
    sorted_mask = cumulative_probs > p
    sorted_mask[:, 1:] = sorted_mask[:, :-1].clone()
    sorted_mask[:, 0] = False
    sorted_logits[sorted_mask] = float('-inf')
    probs = F.softmax(sorted_logits, dim=-1)
    sampled = torch.multinomial(probs, num_samples=1)
    return sorted_idx.gather(-1, sampled)


if __name__ == "__main__":
    print("=== 解码策略演示 ===")
    logits = torch.tensor([[0.1, 2.0, 1.5, 0.3, 0.5]])
    probs = F.softmax(logits, dim=-1)
    print(f"原始 logits: {logits[0].tolist()}")
    print(f"概率分布: {probs[0].tolist()}")

    greedy = logits.argmax(dim=-1, keepdim=True)
    print(f"贪心解码: token {greedy.item()}")

    temp05 = temperature_sample(logits.clone(), 0.01)
    print(f"温度(T=0.01): token {temp05.item()}")

    temp10 = temperature_sample(logits.clone(), 10.0)
    print(f"温度(T=10.0): token {temp10.item()}")

    topk = top_k_sample(logits.clone(), 3)
    print(f"Top-k(k=3): token {topk.item()}")

    topp = top_p_sample(logits.clone(), 0.8)
    print(f"Top-p(p=0.8): token {topp.item()}")