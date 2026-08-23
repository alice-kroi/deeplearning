import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from experiment_tracker import run_experiment_tracker_demo
from metrics_logger import run_metrics_logger_demo
from comparison import run_comparison_demo


def main():
    print("=" * 60)
    print("课程：实验管理 —— 代码演示")
    print("=" * 60)
    run_experiment_tracker_demo()
    print()
    run_metrics_logger_demo()
    print()
    run_comparison_demo()
    print("\n" + "=" * 60)
    print("总结")
    print("=" * 60)
    print("""
实验管理系统：
1. ExperimentTracker: 追踪实验配置、指标、检查点
2. MetricsLogger: 高效指标记录与统计分析
3. ExperimentComparison: 跨实验对比优化效果
""")


if __name__ == "__main__":
    main()