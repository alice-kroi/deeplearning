import torch
import torch.nn as nn
import torch.nn.functional as F


class QNetwork(nn.Module):
    def __init__(self, state_dim, action_dim, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, action_dim),
        )

    def forward(self, s):
        return self.net(s)


class DQNAgent:
    def __init__(self, state_dim, action_dim, hidden=64, lr=0.001, gamma=0.95, epsilon=0.1):
        self.q_net = QNetwork(state_dim, action_dim, hidden)
        self.target_net = QNetwork(state_dim, action_dim, hidden)
        self.target_net.load_state_dict(self.q_net.state_dict())
        self.optimizer = torch.optim.Adam(self.q_net.parameters(), lr=lr)
        self.gamma = gamma
        self.epsilon = epsilon
        self.action_dim = action_dim

    def select_action(self, state, epsilon=None):
        if epsilon is None:
            epsilon = self.epsilon
        if torch.rand(1).item() < epsilon:
            return torch.randint(0, self.action_dim, (1,)).item()
        with torch.no_grad():
            q_values = self.q_net(state)
            return q_values.argmax().item()

    def update_target(self):
        self.target_net.load_state_dict(self.q_net.state_dict())


if __name__ == "__main__":
    print("=== DQN 网络演示 ===")
    state_dim, action_dim = 4, 2
    q_net = QNetwork(state_dim, action_dim)
    total_params = sum(p.numel() for p in q_net.parameters())
    print(f"状态维度: {state_dim}, 动作维度: {action_dim}")
    print(f"参数量: {total_params:,}")
    state = torch.randn(1, state_dim)
    q_values = q_net(state)
    print(f"Q 值: {q_values.tolist()}")

    agent = DQNAgent(state_dim, action_dim)
    action = agent.select_action(state, epsilon=0.0)
    print(f"贪心选择的动作: {action}")
    action_random = agent.select_action(state, epsilon=1.0)
    print(f"随机选择的动作: {action_random}")