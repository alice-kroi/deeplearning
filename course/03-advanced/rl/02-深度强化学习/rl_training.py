import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import sys
import os
try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    HAS_MPL = False

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dqn import QNetwork, DQNAgent
from replay_buffer import ReplayBuffer


class SimpleEnv:
    def __init__(self, size=4):
        self.size = size
        self.start = (0, 0)
        self.goal = (size - 1, size - 1)
        self.trap = (1, 2)
        self.state = self.start

    def reset(self):
        self.state = self.start
        return self._get_state()

    def _get_state(self):
        r, c = self.state
        return np.array([r / self.size, c / self.size], dtype=np.float32)

    def step(self, action):
        r, c = self.state
        if action == 0:
            r = max(0, r - 1)
        elif action == 1:
            r = min(self.size - 1, r + 1)
        elif action == 2:
            c = max(0, c - 1)
        elif action == 3:
            c = min(self.size - 1, c + 1)
        self.state = (r, c)
        if self.state == self.goal:
            return self._get_state(), 1.0, True
        elif self.state == self.trap:
            return self._get_state(), -1.0, True
        else:
            return self._get_state(), -0.01, False


def train_dqn():
    print("=== DQN 训练演示 ===")
    env = SimpleEnv(4)
    state_dim, action_dim = 2, 4
    agent = DQNAgent(state_dim, action_dim, hidden=64, lr=0.001, gamma=0.95, epsilon=0.3)
    buffer = ReplayBuffer(capacity=5000)

    episodes = 200
    batch_size = 32
    target_update_freq = 50
    rewards_per_episode = []
    losses = []

    for ep in range(episodes):
        s = env.reset()
        s_tensor = torch.tensor(s, dtype=torch.float32).unsqueeze(0)
        done = False
        total_reward = 0
        steps = 0
        while not done and steps < 100:
            a = agent.select_action(s_tensor, epsilon=max(0.05, 0.3 * (1 - ep / episodes)))
            s_next, r, done = env.step(a)
            buffer.push(s, a, r, s_next, done)
            s_next_tensor = torch.tensor(s_next, dtype=torch.float32).unsqueeze(0)
            s = s_next
            s_tensor = s_next_tensor
            total_reward += r
            steps += 1

            if len(buffer) >= batch_size:
                batch = buffer.sample(batch_size)
                s_batch, a_batch, r_batch, s_next_batch, done_batch = batch
                q_values = agent.q_net(s_batch).gather(1, a_batch.unsqueeze(1)).squeeze(1)
                with torch.no_grad():
                    max_q_next = agent.target_net(s_next_batch).max(dim=1)[0]
                    target = r_batch + agent.gamma * max_q_next * (1 - done_batch)
                loss = F.mse_loss(q_values, target)
                agent.optimizer.zero_grad()
                loss.backward()
                agent.optimizer.step()
                losses.append(loss.item())

        if (ep + 1) % target_update_freq == 0:
            agent.update_target()
        rewards_per_episode.append(total_reward)
        if (ep + 1) % 50 == 0:
            avg_reward = np.mean(rewards_per_episode[-50:])
            print(f"  Episode {ep + 1}, 平均奖励: {avg_reward:.4f}, 缓冲区大小: {len(buffer)}")

    if HAS_MPL:
        plt.figure(figsize=(12, 4))
        plt.subplot(1, 2, 1)
        plt.plot(rewards_per_episode, alpha=0.5)
        window = 30
        smoothed = np.convolve(rewards_per_episode, np.ones(window)/window, mode='valid')
        plt.plot(range(window-1, len(rewards_per_episode)), smoothed, 'r-', label='滑动平均')
        plt.xlabel('Episode')
        plt.ylabel('累积奖励')
        plt.title('DQN 训练奖励')
        plt.legend()
        plt.grid(True)

        plt.subplot(1, 2, 2)
        if losses:
            plt.plot(losses, alpha=0.5)
            loss_smoothed = np.convolve(losses, np.ones(window)/window, mode='valid')
            plt.plot(range(window-1, len(losses)), loss_smoothed, 'r-', label='滑动平均')
        plt.xlabel('Update')
        plt.ylabel('Loss')
        plt.title('DQN 训练损失')
        plt.legend()
        plt.grid(True)

        plt.tight_layout()
        plt.savefig('dqn_training.png', dpi=100, bbox_inches='tight')
        print("\n  训练结果已保存: dqn_training.png")
        plt.close()

    print("\n=== 测试学到的策略 ===")
    agent.q_net.eval()
    s = env.reset()
    s_tensor = torch.tensor(s, dtype=torch.float32).unsqueeze(0)
    done = False
    steps = 0
    total_reward = 0
    path = [env.state]
    while not done and steps < 20:
        with torch.no_grad():
            a = agent.q_net(s_tensor).argmax().item()
        s, r, done = env.step(a)
        s_tensor = torch.tensor(s, dtype=torch.float32).unsqueeze(0)
        path.append(env.state)
        total_reward += r
        steps += 1
    print(f"  路径: {path}")
    print(f"  总奖励: {total_reward:.2f}")


if __name__ == "__main__":
    train_dqn()