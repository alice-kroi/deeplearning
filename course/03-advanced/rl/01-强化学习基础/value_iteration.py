import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mdp import MDP
from gridworld import GridWorld


def value_iteration(env, gamma=0.95, theta=1e-6, max_iter=1000):
    V = np.zeros((env.size, env.size))
    for _ in range(max_iter):
        delta = 0
        for r in range(env.size):
            for c in range(env.size):
                if (r, c) == env.goal or (r, c) == env.trap:
                    continue
                v = V[r, c]
                best_v = -float('inf')
                for a in range(4):
                    next_r, next_c = r, c
                    if a == 0:
                        next_r = max(0, r - 1)
                    elif a == 1:
                        next_r = min(env.size - 1, r + 1)
                    elif a == 2:
                        next_c = max(0, c - 1)
                    elif a == 3:
                        next_c = min(env.size - 1, c + 1)
                    reward = -0.01
                    if (next_r, next_c) == env.goal:
                        reward = 1.0
                    elif (next_r, next_c) == env.trap:
                        reward = -1.0
                    value = reward + gamma * V[next_r, next_c]
                    best_v = max(best_v, value)
                V[r, c] = best_v
                delta = max(delta, abs(v - best_v))
        if delta < theta:
            break
    policy = np.zeros((env.size, env.size), dtype=int)
    for r in range(env.size):
        for c in range(env.size):
            if (r, c) == env.goal or (r, c) == env.trap:
                continue
            best_a, best_v = 0, -float('inf')
            for a in range(4):
                next_r, next_c = r, c
                if a == 0:
                    next_r = max(0, r - 1)
                elif a == 1:
                    next_r = min(env.size - 1, r + 1)
                elif a == 2:
                    next_c = max(0, c - 1)
                elif a == 3:
                    next_c = min(env.size - 1, c + 1)
                reward = -0.01
                if (next_r, next_c) == env.goal:
                    reward = 1.0
                elif (next_r, next_c) == env.trap:
                    reward = -1.0
                value = reward + gamma * V[next_r, next_c]
                if value > best_v:
                    best_v = value
                    best_a = a
            policy[r, c] = best_a
    return V, policy


if __name__ == "__main__":
    print("=== 值迭代演示 ===")
    env = GridWorld(4)
    V, policy = value_iteration(env, gamma=0.95)
    print("状态值函数 V:")
    for r in range(env.size):
        print(f"  {[f'{V[r, c]:.3f}' for c in range(env.size)]}")
    print("\n最优策略 (0=↑ 1=↓ 2=← 3=→):")
    symbols = {0: '↑', 1: '↓', 2: '←', 3: '→'}
    for r in range(env.size):
        row = []
        for c in range(env.size):
            if (r, c) == env.goal:
                row.append('G')
            elif (r, c) == env.trap:
                row.append('X')
            else:
                row.append(symbols[policy[r, c]])
        print(f"  {row}")