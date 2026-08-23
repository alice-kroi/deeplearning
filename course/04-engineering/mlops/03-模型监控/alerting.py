from typing import Dict, Any, List, Callable
from datetime import datetime


class AlertRule:
    def __init__(self, name: str, condition: Callable[[Dict[str, Any]], bool], severity: str = "warning"):
        self.name = name
        self.condition = condition
        self.severity = severity


class AlertManager:
    def __init__(self):
        self.rules: List[AlertRule] = []
        self.alerts: List[Dict[str, Any]] = []

    def add_rule(self, rule: AlertRule):
        self.rules.append(rule)

    def check(self, metrics: Dict[str, Any]) -> List[Dict[str, Any]]:
        triggered = []
        for rule in self.rules:
            if rule.condition(metrics):
                alert = {
                    "rule": rule.name,
                    "severity": rule.severity,
                    "metrics": metrics,
                    "timestamp": datetime.now().isoformat(),
                }
                triggered.append(alert)
                self.alerts.append(alert)
        return triggered


def run_alerting_demo():
    print("=" * 60)
    print("告警规则演示")
    print("=" * 60)

    manager = AlertManager()

    manager.add_rule(AlertRule(
        "高延迟告警",
        lambda m: m.get("p95_latency_ms", 0) > 100,
        severity="error",
    ))
    manager.add_rule(AlertRule(
        "错误率告警",
        lambda m: m.get("error_rate", 0) > 0.05,
        severity="critical",
    ))
    manager.add_rule(AlertRule(
        "数据漂移告警",
        lambda m: m.get("psi", 0) > 0.2,
        severity="warning",
    ))

    test_metrics = [
        {"p95_latency_ms": 50, "error_rate": 0.01, "psi": 0.05},
        {"p95_latency_ms": 150, "error_rate": 0.02, "psi": 0.08},
        {"p95_latency_ms": 80, "error_rate": 0.08, "psi": 0.15},
        {"p95_latency_ms": 200, "error_rate": 0.12, "psi": 0.25},
    ]

    for i, metrics in enumerate(test_metrics):
        triggered = manager.check(metrics)
        print(f"\n第 {i+1} 次检查:")
        print(f"  指标: {metrics}")
        if triggered:
            for alert in triggered:
                print(f"  ⚠ [{alert['severity']}] {alert['rule']}")
        else:
            print(f"  ✓ 无告警")

    print(f"\n总告警数: {len(manager.alerts)}")


if __name__ == "__main__":
    run_alerting_demo()