"""强化学习基础演示：4x4 格子世界 + Q-Learning 表格算法。
运行：python 01-强化学习基础.py
依赖：numpy（CPU 即可，秒级运行）
"""
import numpy as np


# ---------- 1. 格子世界环境 ----------
class GridWorld:
    """4x4 格子世界。
    起点 (0,0)，终点 (3,3) 奖励 +1，陷阱 (1,2) 奖励 -1。
    每步奖励 -0.01（鼓励尽快到达）。
    动作: 0=上 1=下 2=左 3=右
    """

    def __init__(self, size=4):
        self.size = size
        self.start = (0, 0)
        self.goal = (size - 1, size - 1)
        self.trap = (1, 2)
        self.state = self.start

    def reset(self):
        self.state = self.start
        return self.state

    def step(self, action):
        r, c = self.state
        if action == 0:  # 上
            r = max(0, r - 1)
        elif action == 1:  # 下
            r = min(self.size - 1, r + 1)
        elif action == 2:  # 左
            c = max(0, c - 1)
        elif action == 3:  # 右
            c = min(self.size - 1, c + 1)
        self.state = (r, c)
        # 奖励与终止
        if self.state == self.goal:
            return self.state, 1.0, True
        elif self.state == self.trap:
            return self.state, -1.0, True
        else:
            return self.state, -0.01, False


# ---------- 2. Q-Learning 算法 ----------
def q_learning(env, episodes=500, alpha=0.1, gamma=0.95, epsilon=0.1):
    """表格 Q-Learning。返回 Q 表 (size, size, 4)。"""
    Q = np.zeros((env.size, env.size, 4))
    for ep in range(episodes):
        s = env.reset()
        done = False
        ep_reward = 0
        while not done:
            # ε-贪婪选动作
            if np.random.random() < epsilon:
                a = np.random.randint(4)
            else:
                a = int(Q[s[0], s[1]].argmax())
            s_next, r, done = env.step(a)
            # Q 更新：终止状态不加未来项
            td_target = r + gamma * Q[s_next[0], s_next[1]].max() * (not done)
            Q[s[0], s[1], a] += alpha * (td_target - Q[s[0], s[1], a])
            s = s_next
            ep_reward += r
        if ep % 100 == 0 or ep == episodes - 1:
            # 评估当前策略
            eval_reward = evaluate_policy(env, Q)
            print(
                f"  episode {ep:3d}  train_reward={ep_reward:.2f}  "
                f"eval_reward={eval_reward:.2f}"
            )
    return Q


def evaluate_policy(env, Q, max_steps=50):
    """用贪婪策略评估一次回报。"""
    s = env.reset()
    total = 0
    for _ in range(max_steps):
        a = int(Q[s[0], s[1]].argmax())
        s, r, done = env.step(a)
        total += r
        if done:
            break
    return total


def print_policy(Q):
    """打印学到的策略（箭头表示）。"""
    arrows = ["↑", "↓", "←", "→"]
    env = GridWorld()
    print("  学到的策略:")
    for r in range(env.size):
        print("  ", end="")
        for c in range(env.size):
            if (r, c) == env.goal:
                print(" ★ ", end="")
            elif (r, c) == env.trap:
                print(" ✗ ", end="")
            elif (r, c) == env.start:
                print(" S ", end="")
            else:
                a = int(Q[r, c].argmax())
                print(f" {arrows[a]} ", end="")
        print()


def print_q_values(Q):
    """打印每个状态的最大 Q 值。"""
    env = GridWorld()
    print("  最大 Q 值 V*(s):")
    for r in range(env.size):
        print("  ", end="")
        for c in range(env.size):
            if (r, c) == env.goal:
                print("  +1.0 ", end="")
            elif (r, c) == env.trap:
                print("  -1.0 ", end="")
            else:
                print(f" {Q[r, c].max():+.2f} ", end="")
        print()


def main():
    np.random.seed(0)
    print("=" * 60)
    print("1. 环境介绍")
    env = GridWorld(size=4)
    print(f"  起点: {env.start}  终点: {env.goal}  陷阱: {env.trap}")
    print(f"  动作: 0=上 1=下 2=左 3=右")
    print(f"  奖励: 终点 +1, 陷阱 -1, 每步 -0.01")

    print("=" * 60)
    print("2. Q-Learning 训练")
    Q = q_learning(env, episodes=500, alpha=0.1, gamma=0.95, epsilon=0.1)

    print("=" * 60)
    print("3. 学到的策略")
    print_policy(Q)

    print("=" * 60)
    print("4. 状态值函数 V*(s) = max_a Q*(s,a)")
    print_q_values(Q)

    print("=" * 60)
    print("5. 用学到的策略走一次完整路径")
    s = env.reset()
    path = [s]
    total_reward = 0
    arrows = ["↑", "↓", "←", "→"]
    for step in range(50):
        a = int(Q[s[0], s[1]].argmax())
        s, r, done = env.step(a)
        path.append(s)
        total_reward += r
        if done:
            break
    print(f"  路径: {path}")
    print(f"  步数: {len(path)-1}  总奖励: {total_reward:.3f}")
    if path[-1] == env.goal:
        print(f"  结果: 成功到达终点 ✓")
    elif path[-1] == env.trap:
        print(f"  结果: 掉入陷阱 ✗")
    else:
        print(f"  结果: 未完成")

    print("=" * 60)
    print("6. 探索率对比实验")
    for eps in [0.0, 0.1, 0.3, 0.5]:
        Q_test = np.zeros((4, 4, 4))
        # 简短训练
        for ep in range(200):
            s = env.reset()
            done = False
            while not done:
                if np.random.random() < eps:
                    a = np.random.randint(4)
                else:
                    a = int(Q_test[s[0], s[1]].argmax())
                s_next, r, done = env.step(a)
                td_target = r + 0.95 * Q_test[s_next[0], s_next[1]].max() * (not done)
                Q_test[s[0], s[1], a] += 0.1 * (td_target - Q_test[s[0], s[1], a])
                s = s_next
        eval_r = evaluate_policy(env, Q_test)
        print(f"  epsilon={eps:.1f}  评估奖励={eval_r:.3f}")

    print("=" * 60)
    print("演示完成 ✓  Q-Learning 已学到最优路径")


if __name__ == "__main__":
    main()
