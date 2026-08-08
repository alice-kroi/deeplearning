"""模型监控演示：数据漂移检测（PSI/KL）与指标监控。

本脚本演示：
1. PSI（Population Stability Index）检测特征分布漂移
2. KL 散度检测预测分布漂移
3. 模型性能指标监控（准确率随时间变化）
4. 模拟生产环境中的漂移告警流程

运行：python 03-模型监控.py
依赖：torch（必需），numpy（随 torch 安装）
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# 一、PSI（Population Stability Index）实现
# ============================================================

def compute_psi(expected: torch.Tensor, actual: torch.Tensor, n_bins: int = 10) -> float:
    """计算 PSI（Population Stability Index）。

    PSI 衡量两个分布的差异，常用于检测特征分布漂移。
    PSI < 0.1: 无显著漂移
    0.1 <= PSI < 0.25: 轻微漂移，需关注
    PSI >= 0.25: 显著漂移，需重新训练

    参数：
    - expected: 基准期（训练时）的特征值
    - actual:   当前期的特征值
    - n_bins:   分桶数
    """
    # 用基准数据的分位数定义分桶边界（保证各桶基准占比均衡）
    quantiles = torch.quantile(expected, torch.linspace(0, 1, n_bins + 1))
    # 确保边界严格递增（避免重复值导致空桶）
    quantiles = torch.unique(quantiles)
    if quantiles.numel() < 2:
        return 0.0

    # 统计各桶占比
    expected_counts = torch.histc(expected, bins=quantiles.numel() - 1,
                                   min=quantiles.min().item(),
                                   max=quantiles.max().item())
    actual_counts = torch.histc(actual, bins=quantiles.numel() - 1,
                                 min=quantiles.min().item(),
                                 max=quantiles.max().item())

    # 转为占比，加 epsilon 避免除零
    eps = 1e-6
    expected_pct = expected_counts / expected_counts.sum() + eps
    actual_pct = actual_counts / actual_counts.sum() + eps

    # PSI = Σ (actual% - expected%) * ln(actual% / expected%)
    psi = ((actual_pct - expected_pct) * torch.log(actual_pct / expected_pct)).sum()
    return psi.item()


def demo_psi():
    """演示 PSI 检测特征分布漂移。"""
    print("=" * 60)
    print("一、PSI 检测特征分布漂移")
    print("=" * 60)

    torch.manual_seed(42)
    # 基准数据（训练时的特征分布）
    expected = torch.randn(1000)

    # 场景1：无漂移（同分布采样）
    actual_no_drift = torch.randn(1000)
    psi1 = compute_psi(expected, actual_no_drift)
    print(f"场景1（无漂移）:    PSI = {psi1:.4f}  → {interpret_psi(psi1)}")

    # 场景2：轻微漂移（均值偏移 0.5）
    actual_slight = torch.randn(1000) + 0.5
    psi2 = compute_psi(expected, actual_slight)
    print(f"场景2（轻微漂移）:  PSI = {psi2:.4f}  → {interpret_psi(psi2)}")

    # 场景3：显著漂移（均值偏移 1.5 + 方差变化）
    actual_severe = torch.randn(1000) * 2.0 + 1.5
    psi3 = compute_psi(expected, actual_severe)
    print(f"场景3（显著漂移）:  PSI = {psi3:.4f}  → {interpret_psi(psi3)}")

    print("\n  PSI 判定标准: <0.1 无漂移 | 0.1~0.25 关注 | >=0.25 显著漂移")
    print()


def interpret_psi(psi: float) -> str:
    """根据 PSI 值给出漂移判定。"""
    if psi < 0.1:
        return "✅ 无显著漂移"
    elif psi < 0.25:
        return "⚠️ 轻微漂移，需关注"
    else:
        return "🔴 显著漂移，建议重新训练"


# ============================================================
# 二、KL 散度检测预测分布漂移
# ============================================================

def compute_kl_divergence(p: torch.Tensor, q: torch.Tensor, eps: float = 1e-8) -> float:
    """计算 KL 散度 D(p || q)，衡量预测分布漂移。

    p: 基准期预测概率分布（各类别占比）
    q: 当前期预测概率分布
    """
    p = p + eps
    q = q + eps
    p = p / p.sum()
    q = q / q.sum()
    kl = (p * (p / q).log()).sum()
    return kl.item()


def demo_kl_drift():
    """演示用 KL 散度检测模型预测分布漂移。"""
    print("=" * 60)
    print("二、KL 散度检测预测分布漂移")
    print("=" * 60)

    torch.manual_seed(42)

    # 定义简单模型
    class SimpleClassifier(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = nn.Linear(10, 16)
            self.fc2 = nn.Linear(16, 3)

        def forward(self, x):
            return self.fc2(F.relu(self.fc1(x)))

    model = SimpleClassifier()
    model.eval()

    # 基准期数据（训练分布）
    base_data = torch.randn(500, 10)
    with torch.no_grad():
        base_preds = F.softmax(model(base_data), dim=1)
    # 基准期各类别预测占比
    base_dist = base_preds.mean(dim=0)
    print(f"基准期预测分布: {base_dist.tolist()}")

    # 场景1：同分布数据
    new_data = torch.randn(500, 10)
    with torch.no_grad():
        new_preds = F.softmax(model(new_data), dim=1)
    new_dist = new_preds.mean(dim=0)
    kl1 = compute_kl_divergence(base_dist, new_dist)
    print(f"场景1（同分布）:     KL = {kl1:.6f}  → 无漂移")

    # 场景2：分布偏移数据
    drift_data = torch.randn(500, 10) + 1.0
    with torch.no_grad():
        drift_preds = F.softmax(model(drift_data), dim=1)
    drift_dist = drift_preds.mean(dim=0)
    kl2 = compute_kl_divergence(base_dist, drift_dist)
    print(f"场景2（分布偏移）:   KL = {kl2:.6f}  → 检测到漂移")
    print(f"  漂移后预测分布: {drift_dist.tolist()}")
    print()


# ============================================================
# 三、模型性能指标监控
# ============================================================

def demo_performance_monitoring():
    """模拟模型性能随时间的监控与告警。"""
    print("=" * 60)
    print("三、模型性能指标监控")
    print("=" * 60)

    torch.manual_seed(42)

    class SimpleClassifier(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = nn.Linear(10, 16)
            self.fc2 = nn.Linear(16, 2)

        def forward(self, x):
            return self.fc2(F.relu(self.fc1(x)))

    # "训练"模型
    model = SimpleClassifier()
    X_train = torch.randn(200, 10)
    y_train = (X_train[:, 0] + X_train[:, 1] > 0).long()
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    for _ in range(50):
        opt.zero_grad()
        loss = F.cross_entropy(model(X_train), y_train)
        loss.backward()
        opt.step()
    model.eval()

    # 模拟 10 个时间窗口的线上数据
    # 逐渐引入漂移：数据均值随时间偏移
    print(f"{'窗口':<8} {'准确率':<10} {'PSI(特征)':<12} {'状态'}")
    print("-" * 50)

    baseline = X_train[:, 0]  # 以第一个特征为监控对象
    threshold_acc = 0.80
    threshold_psi = 0.25

    for t in range(10):
        # 逐渐增加漂移幅度
        drift = t * 0.15
        X_new = torch.randn(200, 10) + drift
        y_new = (X_new[:, 0] + X_new[:, 1] > 0).long()

        with torch.no_grad():
            preds = model(X_new).argmax(1)
            acc = (preds == y_new).float().mean().item()

        psi = compute_psi(baseline, X_new[:, 0], n_bins=10)

        # 告警判定
        alerts = []
        if acc < threshold_acc:
            alerts.append("准确率下降")
        if psi >= threshold_psi:
            alerts.append("特征漂移")
        status = " | ".join(alerts) if alerts else "正常"

        flag = "🔴" if alerts else "✅"
        print(f"{flag} 窗口{t:<5} {acc:<10.4f} {psi:<12.4f} {status}")

    print("\n💡 监控策略：准确率下降 + PSI 漂移双重告警，触发后需重新训练")
    print()


# ============================================================
# 四、监控告警规则与响应
# ============================================================

def demo_alert_rules():
    """演示监控告警规则与响应流程。"""
    print("=" * 60)
    print("四、监控告警规则与响应流程")
    print("=" * 60)
    print("""
【监控指标】
  1. 系统指标：QPS、延迟(p99)、错误率、GPU利用率
  2. 模型指标：准确率、置信度分布、预测类别分布
  3. 数据指标：特征PSI、缺失率、异常值比例

【告警规则】
  - 准确率 < 0.80 持续 1 小时       → P1 告警
  - 特征 PSI >= 0.25                → P2 告警
  - 预测分布 KL > 0.1               → P2 告警
  - 推理延迟 p99 > 200ms            → P2 告警
  - 错误率 > 5%                     → P1 告警

【响应流程】
  P1（紧急）：
    → 自动回滚到上一个稳定模型版本
    → 通知 oncall 工程师
    → 排查根因（数据/代码/基础设施）

  P2（警告）：
    → 记录告警，生成漂移报告
    → 触发再训练流水线（CI/CD）
    → 新模型通过验证后灰度发布

【再训练触发】
  - 定时触发（如每周一次）
  - 漂移触发（PSI/KL 超阈值）
  - 精度下降触发（准确率低于阈值）
""")
    print()


# ============================================================
# 主程序
# ============================================================

if __name__ == "__main__":
    print("模型监控演示\n")

    # 1. PSI 漂移检测
    demo_psi()

    # 2. KL 散度检测预测漂移
    demo_kl_drift()

    # 3. 性能指标监控
    demo_performance_monitoring()

    # 4. 告警规则
    demo_alert_rules()

    print("=" * 60)
    print("总结:")
    print("  - PSI 检测特征分布漂移: <0.1 正常 | 0.1~0.25 关注 | >=0.25 漂移")
    print("  - KL 散度检测预测分布漂移，反映模型输入变化的传导")
    print("  - 监控 = 系统指标 + 模型指标 + 数据指标三位一体")
    print("  - 告警触发自动回滚(P1) 或 再训练(P2) 响应")
    print("=" * 60)
