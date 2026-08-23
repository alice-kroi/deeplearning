import numpy as np


class MDP:
    def __init__(self, states, actions, transition_probs, rewards, gamma=0.95):
        self.states = states
        self.actions = actions
        self.P = transition_probs
        self.R = rewards
        self.gamma = gamma
        self.num_states = len(states)
        self.num_actions = len(actions)

    def get_transition(self, state, action):
        return self.P[state][action]

    def get_reward(self, state, action, next_state):
        return self.R[state][action].get(next_state, 0.0)


if __name__ == "__main__":
    print("=== MDP 定义演示 ===")
    states = [(i, j) for i in range(4) for j in range(4)]
    actions = ["上", "下", "左", "右"]
    P = {}
    R = {}
    for s in states:
        P[s] = {}
        R[s] = {}
        for a_idx, a in enumerate(actions):
            P[s][a] = {}
            R[s][a] = {}
            next_s = list(s)
            if a_idx == 0:
                next_s[0] = max(0, next_s[0] - 1)
            elif a_idx == 1:
                next_s[0] = min(3, next_s[0] + 1)
            elif a_idx == 2:
                next_s[1] = max(0, next_s[1] - 1)
            elif a_idx == 3:
                next_s[1] = min(3, next_s[1] + 1)
            next_s = tuple(next_s)
            P[s][a][next_s] = 1.0
            R[s][a][next_s] = -0.01
            if next_s == (3, 3):
                R[s][a][next_s] = 1.0
            if next_s == (1, 2):
                R[s][a][next_s] = -1.0

    mdp = MDP(states, actions, P, R, gamma=0.95)
    print(f"状态数: {mdp.num_states}, 动作数: {mdp.num_actions}")
    print(f"折扣因子: {mdp.gamma}")
    print(f"\n状态 (0,0) 执行 '下' 的转移:")
    print(f"  转移概率: {mdp.get_transition((0, 0), '下')}")
    print(f"  奖励: {mdp.get_reward((0, 0), '下', (1, 0))}")