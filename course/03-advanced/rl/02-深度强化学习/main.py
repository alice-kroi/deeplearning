import torch
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dqn import QNetwork, DQNAgent
from replay_buffer import ReplayBuffer
from target_network import TargetNetwork
from rl_training import train_dqn


def main():
    print("=" * 60)
    print("  深度强化学习 — 完整演示")
    print("=" * 60)
    print("\n【1】DQN 网络")
    print("=" * 60)
    state_dim, action_dim = 2, 4
    q_net = QNetwork(state_dim, action_dim)
    total_params = sum(p.numel() for p in q_net.parameters())
    print(f"  参数量: {total_params:,}")
    s = torch.randn(1, state_dim)
    print(f"  Q 值: {q_net(s).tolist()}")

    print("\n【2】经验回放")
    print("=" * 60)
    buffer = ReplayBuffer(capacity=10000)
    for i in range(100):
        buffer.push([i, i+1], i % 4, float(i) * 0.1, [i+1, i+2], i == 99)
    print(f"  缓冲区大小: {len(buffer)}")
    batch = buffer.sample(16)
    print(f"  采样批次: state={batch[0].shape}")

    print("\n【3】目标网络")
    print("=" * 60)
    agent = DQNAgent(state_dim, action_dim)
    print(f"  目标网络 tau: {agent.target_net}")

    print("\n【4】DQN 训练")
    print("=" * 60)
    train_dqn()

    print("\n" + "=" * 60)
    print("  所有演示完成！")
    print("=" * 60)


if __name__ == "__main__":
    main()