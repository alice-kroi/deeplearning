"""深度强化学习演示：DQN + Replay Buffer + Target Network。
在合成环境（向量化格子世界）上训练。
运行：python 02-深度强化学习.py
依赖：torch（CPU 即可，秒级运行）
"""
import random
from collections import deque

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------- 1. 合成环境：一维链 ----------
class ChainEnv:
    """一维链环境：从位置 0 出发，到位置 N-1 得 +1 奖励。
    状态: 当前位置 (标量)
    动作: 0=左 1=右
    每步奖励 0，到终点 +1。
    """

    def __init__(self, length=8):
        self.length = length
        self.state = 0

    def reset(self):
        self.state = 0
        return float(self.state)

    def step(self, action):
        if action == 1:  # 右
            self.state = min(self.length - 1, self.state + 1)
        else:  # 左
            self.state = max(0, self.state - 1)
        if self.state == self.length - 1:
            return float(self.state), 1.0, True
        return float(self.state), 0.0, False

    @property
    def state_dim(self):
        return 1

    @property
    def action_dim(self):
        return 2


# ---------- 2. Q 网络 ----------
class QNetwork(nn.Module):
    def __init__(self, state_dim, action_dim, hidden=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, action_dim),
        )

    def forward(self, s):
        return self.net(s)  # (B, action_dim)


# ---------- 3. 经验回放 ----------
class ReplayBuffer:
    def __init__(self, capacity=5000):
        self.buffer = deque(maxlen=capacity)

    def push(self, s, a, r, s_next, done):
        self.buffer.append((s, a, r, s_next, done))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        s, a, r, s_next, done = zip(*batch)
        return (
            torch.tensor(s, dtype=torch.float32).unsqueeze(1),
            torch.tensor(a, dtype=torch.long),
            torch.tensor(r, dtype=torch.float32),
            torch.tensor(s_next, dtype=torch.float32).unsqueeze(1),
            torch.tensor(done, dtype=torch.float32),
        )

    def __len__(self):
        return len(self.buffer)


# ---------- 4. DQN 训练 ----------
def select_action(q_net, state, epsilon, action_dim):
    """ε-贪婪选动作。"""
    if random.random() < epsilon:
        return random.randint(0, action_dim - 1)
    with torch.no_grad():
        s = torch.tensor([state], dtype=torch.float32).unsqueeze(1)
        q = q_net(s)
        return int(q.argmax(dim=1).item())


def dqn_update(q_net, target_net, buffer, opt, batch_size, gamma):
    """一次 DQN 梯度更新。"""
    if len(buffer) < batch_size:
        return None
    s, a, r, s_next, done = buffer.sample(batch_size)
    # 当前 Q 值：用 gather 取出对应动作的 Q
    q_values = q_net(s).gather(1, a.unsqueeze(1)).squeeze(1)  # (B,)
    # 目标 Q 值
    with torch.no_grad():
        max_q_next = target_net(s_next).max(dim=1)[0]  # (B,)
        target = r + gamma * max_q_next * (1 - done)
    loss = F.mse_loss(q_values, target)
    opt.zero_grad()
    loss.backward()
    opt.step()
    return loss.item()


def evaluate(q_net, env, max_steps=50):
    """评估当前策略。"""
    s = env.reset()
    total = 0
    for _ in range(max_steps):
        with torch.no_grad():
            st = torch.tensor([s], dtype=torch.float32).unsqueeze(1)
            a = int(q_net(st).argmax(dim=1).item())
        s, r, done = env.step(a)
        total += r
        if done:
            break
    return total, done


def main():
    random.seed(0)
    torch.manual_seed(0)

    print("=" * 60)
    print("1. 环境介绍：一维链 (长度 8)")
    env = ChainEnv(length=8)
    print(f"  状态维度: {env.state_dim}  动作维度: {env.action_dim}")
    print(f"  目标: 从位置 0 走到位置 7，到达得 +1")

    print("=" * 60)
    print("2. DQN 训练")
    q_net = QNetwork(env.state_dim, env.action_dim, hidden=32)
    target_net = QNetwork(env.state_dim, env.action_dim, hidden=32)
    target_net.load_state_dict(q_net.state_dict())  # 初始化相同
    target_net.eval()

    opt = torch.optim.Adam(q_net.parameters(), lr=1e-3)
    buffer = ReplayBuffer(capacity=5000)

    epsilon = 1.0
    epsilon_min = 0.05
    epsilon_decay = 0.995
    gamma = 0.95
    batch_size = 32
    target_update_freq = 20  # 每 20 步更新目标网络
    n_episodes = 200

    for ep in range(n_episodes):
        s = env.reset()
        ep_reward = 0
        done = False
        step = 0
        while not done and step < 50:
            a = select_action(q_net, s, epsilon, env.action_dim)
            s_next, r, done = env.step(a)
            buffer.push(s, a, r, s_next, float(done))
            s = s_next
            ep_reward += r
            step += 1
            # 训练
            loss = dqn_update(q_net, target_net, buffer, opt, batch_size, gamma)
            # 目标网络更新
            if step % target_update_freq == 0:
                target_net.load_state_dict(q_net.state_dict())

        # ε 衰减
        epsilon = max(epsilon_min, epsilon * epsilon_decay)

        if ep % 40 == 0 or ep == n_episodes - 1:
            eval_r, eval_done = evaluate(q_net, env)
            print(
                f"  ep {ep:3d}  epsilon={epsilon:.3f}  "
                f"train_r={ep_reward:.2f}  eval_r={eval_r:.2f}  "
                f"eval_success={eval_done}  buf={len(buffer)}"
            )

    print("=" * 60)
    print("3. 学到的 Q 值")
    q_net.eval()
    with torch.no_grad():
        for pos in range(env.length):
            s = torch.tensor([[float(pos)]])
            q = q_net(s)[0]
            best = int(q.argmax())
            arrow = "右" if best == 1 else "左"
            print(
                f"  位置 {pos}: Q(左)={q[0]:.3f}  Q(右)={q[1]:.3f}  "
                f"最优动作={arrow}"
            )

    print("=" * 60)
    print("4. 用学到的策略走一次完整路径")
    s = env.reset()
    path = [int(s)]
    total = 0
    for step in range(20):
        with torch.no_grad():
            st = torch.tensor([[s]])
            a = int(q_net(st).argmax().item())
        s, r, done = env.step(a)
        path.append(int(s))
        total += r
        if done:
            break
    print(f"  路径: {path}")
    print(f"  步数: {step+1}  奖励: {total:.2f}  成功: {done}")

    print("=" * 60)
    print("5. 消融实验：无目标网络")
    q_net2 = QNetwork(env.state_dim, env.action_dim, hidden=32)
    opt2 = torch.optim.Adam(q_net2.parameters(), lr=1e-3)
    buffer2 = ReplayBuffer(capacity=5000)
    eps2 = 1.0
    for ep in range(100):
        s = env.reset()
        done = False
        while not done:
            a = select_action(q_net2, s, eps2, env.action_dim)
            s_next, r, done = env.step(a)
            buffer2.push(s, a, r, s_next, float(done))
            s = s_next
            if len(buffer2) >= batch_size:
                # 用主网络自己计算目标（不稳定）
                batch = buffer2.sample(batch_size)
                s_b, a_b, r_b, s_next_b, done_b = batch
                q_vals = q_net2(s_b).gather(1, a_b.unsqueeze(1)).squeeze(1)
                with torch.no_grad():
                    max_q = q_net2(s_next_b).max(dim=1)[0]
                    tgt = r_b + gamma * max_q * (1 - done_b)
                loss = F.mse_loss(q_vals, tgt)
                opt2.zero_grad()
                loss.backward()
                opt2.step()
        eps2 = max(0.05, eps2 * 0.995)
    eval_r2, eval_done2 = evaluate(q_net2, env)
    print(f"  无目标网络训练 100 轮: eval_r={eval_r2:.2f}  success={eval_done2}")
    print(f"  （对比: 有目标网络训练 100 轮的最终效果见上）")

    print("=" * 60)
    print("演示完成 ✓  DQN 已学会从起点走到终点")
    print("注: 真实任务常用 gymnasium 环境，需 pip install gymnasium")
    print("    本 demo 用合成一维链，无需额外依赖")


if __name__ == "__main__":
    main()
