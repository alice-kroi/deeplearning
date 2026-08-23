import torch
import time


class ContinuousBatching:
    def __init__(self, max_batch_size: int = 8):
        self.max_batch_size = max_batch_size
        self.queue = []

    def add_request(self, req_id: int, tokens: torch.Tensor):
        self.queue.append({"id": req_id, "tokens": tokens, "status": "pending"})

    def get_batch(self) -> list:
        ready = [r for r in self.queue if r["status"] == "pending"]
        batch = ready[:self.max_batch_size]
        for r in batch:
            r["status"] = "processing"
        return batch

    def step(self, logits_fn):
        batch = self.get_batch()
        if not batch:
            return None
        max_len = max(r["tokens"].shape[0] for r in batch)
        padded = torch.zeros(len(batch), max_len, dtype=torch.long)
        for i, r in enumerate(batch):
            padded[i, :r["tokens"].shape[0]] = r["tokens"]
        logits = logits_fn(padded)
        for r in batch:
            r["status"] = "done"
        self.queue = [r for r in self.queue if r["status"] != "done"]
        return logits


def run_continuous_batching():
    print("=" * 60)
    print("连续批处理演示")
    print("=" * 60)

    torch.manual_seed(42)
    cb = ContinuousBatching(max_batch_size=4)
    for i in range(6):
        cb.add_request(i, torch.randint(0, 100, (torch.randint(3, 8),)))

    def mock_logits(x):
        return torch.randn(x.shape[0], x.shape[1], 100)

    for step in range(3):
        logits = cb.step(mock_logits)
        if logits is not None:
            print(f"  Step {step}: batch_size={logits.shape[0]}, logits={logits.shape}")

    print("\n连续批处理: 动态批处理，提高 GPU 利用率")


if __name__ == "__main__":
    run_continuous_batching()