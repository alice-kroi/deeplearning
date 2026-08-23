import torch
import torch.nn as nn
import torch.nn.functional as F


class TinyPolicy(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, embed_dim)
        self.rnn = nn.GRU(embed_dim, hidden, batch_first=True)
        self.head = nn.Linear(hidden, vocab_size)
        self.vocab_size = vocab_size

    def forward(self, tokens):
        x = self.emb(tokens)
        h, _ = self.rnn(x)
        return self.head(h)

    def log_prob(self, tokens):
        logits = self.forward(tokens)
        log_probs = F.log_softmax(logits[:, :-1], dim=-1)
        target = tokens[:, 1:]
        nll = log_probs.gather(2, target.unsqueeze(-1)).squeeze(-1)
        return nll.sum(dim=-1)

    def sample(self, prompt, max_len=5):
        out = prompt
        for _ in range(max_len):
            logits = self.forward(out)[:, -1, :]
            nxt = logits.argmax(dim=-1, keepdim=True)
            out = torch.cat([out, nxt], dim=1)
        return out[:, prompt.size(1):]


def ppo_loss(log_ratio, advantage, eps_clip=0.2):
    ratio = log_ratio.exp()
    surr1 = ratio * advantage
    surr2 = torch.clamp(ratio, 1 - eps_clip, 1 + eps_clip) * advantage
    return -torch.min(surr1, surr2).mean()


if __name__ == "__main__":
    print("=== PPO 损失演示 ===")
    vocab_size, embed_dim, hidden = 32, 16, 32
    policy = TinyPolicy(vocab_size, embed_dim, hidden)
    total_params = sum(p.numel() for p in policy.parameters())
    print(f"策略网络参数量: {total_params:,}")

    tokens = torch.randint(1, vocab_size, (2, 10))
    log_prob = policy.log_prob(tokens)
    print(f"对数概率: {log_prob.tolist()}")

    log_ratio = torch.randn(2) * 0.1
    advantage = torch.randn(2)
    loss = ppo_loss(log_ratio, advantage)
    print(f"PPO clipped 损失: {loss.item():.4f}")