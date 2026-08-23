import torch
import torch.nn as nn


class TargetNetwork:
    def __init__(self, q_network, tau=0.005):
        self.target_network = type(q_network)(
            q_network.net[0].in_features,
            q_network.net[-1].out_features,
            q_network.net[1].out_features
        )
        self.target_network.load_state_dict(q_network.state_dict())
        self.tau = tau

    def hard_update(self, q_network):
        self.target_network.load_state_dict(q_network.state_dict())

    def soft_update(self, q_network):
        for target_param, param in zip(self.target_network.parameters(), q_network.parameters()):
            target_param.data.copy_(self.tau * param.data + (1.0 - self.tau) * target_param.data)

    def get_network(self):
        return self.target_network


if __name__ == "__main__":
    print("=== 目标网络演示 ===")
    from dqn import QNetwork
    state_dim, action_dim = 4, 2
    q_net = QNetwork(state_dim, action_dim)
    target_net = TargetNetwork(q_net, tau=0.01)
    print(f"目标网络 tau: {target_net.tau}")
    state = torch.randn(1, state_dim)
    with torch.no_grad():
        q_values = q_net(state)
        target_values = target_net.get_network()(state)
    print(f"Q 网络输出: {q_values.tolist()}")
    print(f"目标网络输出: {target_values.tolist()}")
    print(f"初始差异: {(q_values - target_values).abs().max().item():.6f}")

    for _ in range(10):
        q_net.net[0].weight.data += 0.01
        target_net.soft_update(q_net)
    with torch.no_grad():
        q_values = q_net(state)
        target_values = target_net.get_network()(state)
    print(f"更新后差异: {(q_values - target_values).abs().max().item():.6f}")