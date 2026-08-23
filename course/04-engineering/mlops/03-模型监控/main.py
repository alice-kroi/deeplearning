import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from drift_detection import run_drift_detection
from performance_monitor import run_performance_monitor_demo
from alerting import run_alerting_demo


def main():
    print("=" * 60)
    print("课程：模型监控 —— 代码演示")
    print("=" * 60)
    run_drift_detection()
    print()
    run_performance_monitor_demo()
    print()
    run_alerting_demo()
    print("\n" + "=" * 60)
    print("总结")
    print("=" * 60)
    print("""
模型监控三大维度：
1. 数据漂移: PSI/KL 散度检测输入分布变化
2. 性能监控: P50/P95/P99 延迟、错误率
3. 告警系统: 基于规则的实时告警触发
""")


if __name__ == "__main__":
    main()