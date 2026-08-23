import time
import threading
from collections import deque
from typing import Dict, Any, List
from statistics import mean, stdev


class PerformanceMonitor:
    def __init__(self, window_size: int = 100):
        self.window_size = window_size
        self.latencies: deque = deque(maxlen=window_size)
        self.throughput: deque = deque(maxlen=window_size)
        self.error_rates: deque = deque(maxlen=window_size)
        self._lock = threading.Lock()

    def record_inference(self, latency_ms: float, success: bool = True):
        with self._lock:
            self.latencies.append(latency_ms)
            self.error_rates.append(0.0 if success else 1.0)

    def get_stats(self) -> Dict[str, Any]:
        with self._lock:
            if not self.latencies:
                return {"status": "no_data"}
            lat_list = list(self.latencies)
            err_list = list(self.error_rates)
            return {
                "p50_latency_ms": sorted(lat_list)[len(lat_list) // 2],
                "p95_latency_ms": sorted(lat_list)[int(len(lat_list) * 0.95)],
                "p99_latency_ms": sorted(lat_list)[int(len(lat_list) * 0.99)],
                "avg_latency_ms": mean(lat_list),
                "std_latency_ms": stdev(lat_list) if len(lat_list) > 1 else 0,
                "error_rate": mean(err_list),
                "sample_count": len(lat_list),
            }


def run_performance_monitor_demo():
    print("=" * 60)
    print("性能监控演示")
    print("=" * 60)

    monitor = PerformanceMonitor(window_size=50)

    import random
    for _ in range(100):
        latency = max(1, random.gauss(50, 10))
        success = random.random() > 0.02
        monitor.record_inference(latency, success)

    stats = monitor.get_stats()
    print("性能统计 (100 次推理):")
    for k, v in stats.items():
        if isinstance(v, float):
            print(f"  {k}: {v:.2f}")
        else:
            print(f"  {k}: {v}")

    print("\n性能监控核心指标：")
    print("  1. P50/P95/P99 延迟: 不同百分位的响应时间")
    print("  2. 错误率: 失败请求占比")
    print("  3. 吞吐量: 每秒处理请求数")


if __name__ == "__main__":
    run_performance_monitor_demo()