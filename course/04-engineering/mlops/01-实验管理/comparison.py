import json
import os
from typing import Dict, Any, List


class ExperimentComparison:
    def __init__(self):
        self.experiments: Dict[str, Dict[str, Any]] = {}

    def add_experiment(self, name: str, summary: Dict[str, Any]):
        self.experiments[name] = summary

    def compare(self, metric: str = "val_loss") -> str:
        lines = [f"实验对比 - 指标: {metric}", "-" * 60]
        for name, summary in self.experiments.items():
            config = summary.get("config", {})
            logs = summary.get("metrics", [])
            if logs:
                values = [m.get(metric, 0) for m in logs if metric in m]
                if values:
                    best = min(values) if "loss" in metric else max(values)
                    lines.append(f"{name}: {metric} 最优 = {best:.4f}")
                else:
                    lines.append(f"{name}: 无 {metric} 数据")
            else:
                lines.append(f"{name}: 无指标数据")
        return "\n".join(lines)

    def compare_configs(self) -> str:
        lines = ["配置对比", "-" * 60]
        all_keys = set()
        for summary in self.experiments.values():
            all_keys.update(summary.get("config", {}).keys())
        for key in sorted(all_keys):
            row = [key]
            for name in self.experiments:
                config = self.experiments[name].get("config", {})
                row.append(str(config.get(key, "-")))
            lines.append(" | ".join(row))
        return "\n".join(lines)


def run_comparison_demo():
    print("=" * 60)
    print("实验对比演示")
    print("=" * 60)

    comp = ExperimentComparison()

    comp.add_experiment("exp_adam", {
        "config": {"optimizer": "Adam", "lr": 0.01, "batch_size": 32},
        "metrics": [
            {"step": 0, "val_loss": 2.5, "accuracy": 0.3},
            {"step": 50, "val_loss": 1.2, "accuracy": 0.7},
            {"step": 100, "val_loss": 0.8, "accuracy": 0.82},
        ],
    })

    comp.add_experiment("exp_adamw", {
        "config": {"optimizer": "AdamW", "lr": 0.01, "batch_size": 32},
        "metrics": [
            {"step": 0, "val_loss": 2.4, "accuracy": 0.32},
            {"step": 50, "val_loss": 1.0, "accuracy": 0.75},
            {"step": 100, "val_loss": 0.6, "accuracy": 0.88},
        ],
    })

    comp.add_experiment("exp_sgd", {
        "config": {"optimizer": "SGD", "lr": 0.1, "batch_size": 32},
        "metrics": [
            {"step": 0, "val_loss": 2.8, "accuracy": 0.25},
            {"step": 50, "val_loss": 1.8, "accuracy": 0.55},
            {"step": 100, "val_loss": 1.1, "accuracy": 0.72},
        ],
    })

    print(comp.compare("val_loss"))
    print()
    print(comp.compare("accuracy"))
    print()
    print(comp.compare_configs())


if __name__ == "__main__":
    run_comparison_demo()