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
from gridworld import GridWorld


def q_learning(env, episodes=500, alpha=0.1, gamma=0.95, epsilon=0.1):
    Q = np.zeros((env.size, env.size, 4))
    rewards_per_episode = []
    for ep in range(episodes):
        s = env.reset()
        done = False
        total_reward = 0
        while not done:
            if np.random.random() < epsilon:
                a = np.random.randint(4)
            else:
                a = Q[s[0], s[1]].argmax()
            s_next, r, done = env.step(a)
            td_target = r + gamma * Q[s_next[0], s_next[1]].max() * (not done)
            Q[s[0], s[1], a] += alpha * (td_target - Q[s[0], s[1], a])
            s = s_next
            total_reward += r
        rewards_per_episode.append(total_reward)
        epsilon = max(0.01, epsilon * 0.995)
    return Q, rewards_per_episode


def train_and_visualize():
    print("=== Q-Learning 训练演示 ===")
    env = GridWorld(4)
    Q, rewards = q_learning(env, episodes=500, alpha=0.1, gamma=0.95, epsilon=0.1)
    print(f"训练完成，共 500 回合")
    print(f"最终 Q 表:")
    for r in range(env.size):
        for c in range(env.size):
            if (r, c) == env.goal or (r, c) == env.trap:
                continue
            best_a = Q[r, c].argmax()
            symbols = {0: '↑', 1: '↓', 2: '←', 3: '→'}
            print(f"  ({r},{c}): Q={[f'{Q[r,c,a]:.3f}' for a in range(4)]}, 最优: {symbols[best_a]}")

    if HAS_MPL:
        plt.figure(figsize=(10, 4))
        plt.plot(rewards, alpha=0.5, label='每回合奖励')
        window = 50
        smoothed = np.convolve(rewards, np.ones(window) / window, mode='valid')
        plt.plot(range(window - 1, len(rewards)), smoothed, 'r-', label=f'{window}回合滑动平均')
        plt.xlabel('回合')
        plt.ylabel('累积奖励')
        plt.title('Q-Learning 训练曲线')
        plt.legend()
        plt.grid(True)
        plt.savefig('q_learning_rewards.png', dpi=100, bbox_inches='tight')
        print("\n  训练曲线已保存: q_learning_rewards.png")
        plt.close()

    print("\n=== 测试学到的策略 ===")
    s = env.reset()
    done = False
    steps = 0
    total_reward = 0
    path = [s]
    while not done and steps < 20:
        a = Q[s[0], s[1]].argmax()
        s, r, done = env.step(a)
        path.append(s)
        total_reward += r
        steps += 1
    print(f"  路径: {path}")
    print(f"  步数: {steps}, 总奖励: {total_reward:.2f}")
    if s == env.goal:
        print("  成功到达终点！")
    else:
        print("  未到达终点")


if __name__ == "__main__":
    train_and_visualize()