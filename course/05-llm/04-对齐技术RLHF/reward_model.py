import torch
import torch.nn as nn


class RewardModel(nn.Module):
    def __init__(self, d_model: int = 64):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(64, 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(),
        )
        self.score_head = nn.Linear(64, 1)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        features = self.backbone(hidden)
        return self.score_head(features).squeeze(-1)


def bradley_terry_loss(chosen_scores: torch.Tensor, rejected_scores: torch.Tensor) -> torch.Tensor:
    return -torch.nn.functional.logsigmoid(chosen_scores - rejected_scores).mean()


def run_reward_model_demo():
    print("=" * 60)
    print("奖励模型 (Bradley-Terry) 演示")
    print("=" * 60)

    torch.manual_seed(42)
    rm = RewardModel()

    chosen = torch.randn(4, 64)
    rejected = torch.randn(4, 64)

    chosen_scores = rm(chosen)
    rejected_scores = rm(rejected)
    loss = bradley_terry_loss(chosen_scores, rejected_scores)

    print(f"Chosen 分数: {chosen_scores.tolist()}")
    print(f"Rejected 分数: {rejected_scores.tolist()}")
    print(f"BT Loss: {loss.item():.4f}")

    optimizer = torch.optim.AdamW(rm.parameters(), lr=0.001)
    for step in range(3):
        chosen_s = rm(chosen + 0.1 * step)
        rejected_s = rm(rejected - 0.1 * step)
        loss = bradley_terry_loss(chosen_s, rejected_s)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        print(f"  Step {step}: loss={loss.item():.4f}, chosen>rejected: {(chosen_s > rejected_s).float().mean().item():.2f}")

    print("\n奖励模型: 学习对响应对进行偏好排序")


if __name__ == "__main__":
    run_reward_model_demo()