import torch
import torch.nn as nn
import torch.nn.functional as F


class RewardModel(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, embed_dim)
        self.net = nn.Sequential(
            nn.Linear(embed_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, tokens):
        x = self.emb(tokens).mean(dim=1)
        return self.net(x).squeeze(-1)


def reward_model_loss(rm, prompt, y_win, y_lose):
    r_win = rm(torch.cat([prompt, y_win], dim=1))
    r_lose = rm(torch.cat([prompt, y_lose], dim=1))
    return -F.logsigmoid(r_win - r_lose).mean()


if __name__ == "__main__":
    print("=== 奖励模型演示 ===")
    vocab_size, embed_dim, hidden = 32, 16, 32
    rm = RewardModel(vocab_size, embed_dim, hidden)
    total_params = sum(p.numel() for p in rm.parameters())
    print(f"词表: {vocab_size}, 嵌入: {embed_dim}, 隐藏层: {hidden}")
    print(f"参数量: {total_params:,}")

    prompt = torch.randint(1, vocab_size, (2, 5))
    y_win = torch.randint(1, vocab_size, (2, 8))
    y_lose = torch.randint(1, vocab_size, (2, 8))
    loss = reward_model_loss(rm, prompt, y_win, y_lose)
    print(f"奖励模型损失: {loss.item():.4f}")

    r_win = rm(torch.cat([prompt, y_win], dim=1))
    r_lose = rm(torch.cat([prompt, y_lose], dim=1))
    print(f"偏好回答奖励: {r_win.tolist()}")
    print(f"非偏好回答奖励: {r_lose.tolist()}")