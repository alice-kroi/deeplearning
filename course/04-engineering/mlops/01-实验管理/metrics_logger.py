import time
import json
import os
from typing import Dict, Any, List
from collections import defaultdict


class MetricsLogger:
    def __init__(self, log_dir: str = "./metrics_logs"):
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)
        self._buffers: Dict[str, List[float]] = defaultdict(list)

    def log(self, name: str, value: float, step: int = 0):
        self._buffers[name].append({"step": step, "value": value, "time": time.time()})

    def get_history(self, name: str) -> List[Dict[str, Any]]:
        return self._buffers.get(name, [])

    def get_latest(self, name: str) -> float:
        history = self.get_history(name)
        return history[-1]["value"] if history else 0.0

    def compute_statistics(self, name: str) -> Dict[str, float]:
        history = self.get_history(name)
        if not history:
            return {}
        values = [h["value"] for h in history]
        n = len(values)
        mean = sum(values) / n
        variance = sum((v - mean) ** 2 for v in values) / n
        return {
            "count": n,
            "mean": mean,
            "min": min(values),
            "max": max(values),
            "std": variance ** 0.5,
            "last": values[-1],
        }

    def flush(self):
        for name, entries in self._buffers.items():
            path = os.path.join(self.log_dir, f"{name}.jsonl")
            with open(path, "a", encoding="utf-8") as f:
                for entry in entries:
                    f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        self._buffers.clear()


def run_metrics_logger_demo():
    print("=" * 60)
    print("指标日志演示")
    print("=" * 60)

    logger = MetricsLogger()

    for step in range(50):
        logger.log("train_loss", 2.0 * (0.95 ** step), step)
        logger.log("val_loss", 2.2 * (0.93 ** step), step)
        logger.log("accuracy", 1.0 - 0.9 * (0.97 ** step), step)

    for name in ["train_loss", "val_loss", "accuracy"]:
        stats = logger.compute_statistics(name)
        print(f"\n{name}:")
        for k, v in stats.items():
            print(f"  {k}: {v:.4f}")

    print("\n指标日志核心思想：")
    print("  1. 缓冲区写入，减少 IO 开销")
    print("  2. 统计信息：均值、最大/最小、标准差")
    print("  3. 持久化：JSONL 格式，便于后续分析")


if __name__ == "__main__":
    run_metrics_logger_demo()