import random
from collections import deque
import torch


class ReplayBuffer:
    def __init__(self, capacity=10000):
        self.buffer = deque(maxlen=capacity)

    def push(self, s, a, r, s_next, done):
        self.buffer.append((s, a, r, s_next, done))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        s, a, r, s_next, done = zip(*batch)
        return (
            torch.tensor(s, dtype=torch.float32),
            torch.tensor(a, dtype=torch.long),
            torch.tensor(r, dtype=torch.float32),
            torch.tensor(s_next, dtype=torch.float32),
            torch.tensor(done, dtype=torch.float32),
        )

    def __len__(self):
        return len(self.buffer)

    def clear(self):
        self.buffer.clear()


if __name__ == "__main__":
    print("=== 经验回放缓冲区演示 ===")
    buffer = ReplayBuffer(capacity=100)
    for i in range(50):
        s = [float(i), float(i + 1)]
        a = i % 2
        r = float(i) * 0.1
        s_next = [float(i + 1), float(i + 2)]
        done = (i == 49)
        buffer.push(s, a, r, s_next, done)
    print(f"缓冲区大小: {len(buffer)}")
    batch = buffer.sample(8)
    print(f"采样批次: state={batch[0].shape}, action={batch[1].shape}")
    print(f"  reward: {batch[2].tolist()}")
    print(f"  done: {batch[4].tolist()}")