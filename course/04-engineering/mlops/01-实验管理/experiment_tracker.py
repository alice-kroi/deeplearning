import torch
import torch.nn as nn
import time
import json
import os
from typing import Dict, Any, List


class ExperimentTracker:
    def __init__(self, experiment_name: str, log_dir: str = "./experiments"):
        self.experiment_name = experiment_name
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)
        self.config: Dict[str, Any] = {}
        self.metrics: List[Dict[str, Any]] = []
        self.start_time = time.time()
        self._checkpoints: List[str] = []

    def log_config(self, config: Dict[str, Any]):
        self.config.update(config)

    def log_metrics(self, step: int, metrics: Dict[str, float]):
        entry = {"step": step, "timestamp": time.time(), **metrics}
        self.metrics.append(entry)

    def save_checkpoint(self, model: nn.Module, step: int):
        path = os.path.join(self.log_dir, f"{self.experiment_name}_step{step}.pt")
        torch.save({"step": step, "model_state": model.state_dict()}, path)
        self._checkpoints.append(path)
        return path

    def get_best_step(self, metric_name: str = "val_loss", mode: str = "min") -> int:
        if not self.metrics:
            return -1
        candidates = [m for m in self.metrics if metric_name in m]
        if not candidates:
            return -1
        if mode == "min":
            best = min(candidates, key=lambda x: x[metric_name])
        else:
            best = max(candidates, key=lambda x: x[metric_name])
        return best["step"]

    def summary(self) -> Dict[str, Any]:
        elapsed = time.time() - self.start_time
        return {
            "name": self.experiment_name,
            "elapsed_seconds": elapsed,
            "config": self.config,
            "num_logs": len(self.metrics),
            "checkpoints": self._checkpoints,
        }

    def save_summary(self):
        summary = self.summary()
        path = os.path.join(self.log_dir, f"{self.experiment_name}_summary.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        return path


def run_experiment_tracker_demo():
    print("=" * 60)
    print("实验追踪演示")
    print("=" * 60)

    tracker = ExperimentTracker("demo_experiment")

    tracker.log_config({
        "model": "MLP",
        "hidden_dim": 128,
        "learning_rate": 0.001,
        "batch_size": 32,
        "optimizer": "AdamW",
    })

    for step in range(100):
        train_loss = 1.0 / (1 + step * 0.05) + 0.02 * (step % 10)
        val_loss = 1.0 / (1 + step * 0.03) + 0.05
        tracker.log_metrics(step, {
            "train_loss": train_loss,
            "val_loss": val_loss,
            "accuracy": 1 - val_loss,
        })

    best_step = tracker.get_best_step("val_loss", "min")
    print(f"最佳验证步: {best_step}")
    print(f"总记录数: {len(tracker.metrics)}")

    summary = tracker.summary()
    print(f"实验耗时: {summary['elapsed_seconds']:.2f}s")

    summary_path = tracker.save_summary()
    print(f"摘要已保存: {summary_path}")

    print("\n实验追踪核心功能：")
    print("  1. 配置管理：记录所有超参数")
    print("  2. 指标追踪：实时记录训练/验证指标")
    print("  3. 检查点保存：定期保存模型权重")
    print("  4. 实验对比：跨实验比较性能")


if __name__ == "__main__":
    run_experiment_tracker_demo()