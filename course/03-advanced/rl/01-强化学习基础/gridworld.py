import numpy as np


class GridWorld:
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
            return self.state, 1.0, True
        elif self.state == self.trap:
            return self.state, -1.0, True
        else:
            return self.state, -0.01, False

    def render(self):
        symbols = {0: '↑', 1: '↓', 2: '←', 3: '→'}
        grid = []
        for r in range(self.size):
            row = []
            for c in range(self.size):
                if (r, c) == self.state:
                    row.append('A')
                elif (r, c) == self.goal:
                    row.append('G')
                elif (r, c) == self.trap:
                    row.append('X')
                else:
                    row.append('.')
            grid.append(row)
        for row in grid:
            print('  '.join(row))
        print("  动作: 0=上 1=下 2=左 3=右")


if __name__ == "__main__":
    print("=== 格子世界环境演示 ===")
    env = GridWorld(4)
    print(f"起点: {env.start}, 终点: {env.goal}, 陷阱: {env.trap}")
    print("\n初始状态:")
    env.render()
    print("\n执行 下 动作:")
    state, reward, done = env.step(1)
    print(f"  新状态: {state}, 奖励: {reward}, 结束: {done}")
    env.render()
    print("\n执行 右 动作:")
    state, reward, done = env.step(3)
    print(f"  新状态: {state}, 奖励: {reward}, 结束: {done}")
    env.render()