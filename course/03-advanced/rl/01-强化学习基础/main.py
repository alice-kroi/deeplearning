import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mdp import MDP
from gridworld import GridWorld
from value_iteration import value_iteration
from q_learning import q_learning, train_and_visualize


def main():
    print("=" * 60)
    print("  强化学习基础 — 完整演示")
    print("=" * 60)
    print("\n【1】MDP 定义")
    print("=" * 60)
    env = GridWorld(4)
    print(f"  格子世界: {env.size}x{env.size}")
    print(f"  起点: {env.start}, 终点: {env.goal}, 陷阱: {env.trap}")

    print("\n【2】值迭代")
    print("=" * 60)
    V, policy = value_iteration(env, gamma=0.95)
    print("  状态值函数:")
    for r in range(env.size):
        print(f"    {[f'{V[r, c]:.3f}' for c in range(env.size)]}")

    print("\n【3】Q-Learning 训练")
    print("=" * 60)
    train_and_visualize()

    print("\n" + "=" * 60)
    print("  所有演示完成！")
    print("=" * 60)


if __name__ == "__main__":
    main()