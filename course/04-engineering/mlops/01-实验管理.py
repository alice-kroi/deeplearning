"""实验管理演示：MLflow Tracking 与 TensorBoard SummaryWriter。

本脚本演示：
1. 使用 MLflow 本地 tracking 记录参数、指标、模型（本地文件存储）
2. 使用 TensorBoard SummaryWriter 记录训练曲线
3. 一个简单的训练循环，同时记录到 MLflow 和 TensorBoard
4. 对比两个实验管理工具的特点

运行：python 01-实验管理.py
依赖：torch（必需），mlflow / tensorboard（可选，缺失时打印提示）
"""

import os
import tempfile

import torch
import torch.nn as nn
import torch.nn.functional as F

# MLflow 为可选依赖
try:
    import mlflow
    import mlflow.pytorch
    HAS_MLFLOW = True
except ImportError:
    HAS_MLFLOW = False

# TensorBoard 为可选依赖
try:
    from torch.utils.tensorboard import SummaryWriter
    HAS_TB = True
except (ImportError, Exception):
    HAS_TB = False


# ============================================================
# 一、定义模型与数据
# ============================================================

class SimpleNet(nn.Module):
    """用于实验管理演示的简单模型。"""

    def __init__(self, in_dim=10, hid_dim=16, out_dim=2):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hid_dim)
        self.fc2 = nn.Linear(hid_dim, out_dim)

    def forward(self, x):
        return self.fc2(F.relu(self.fc1(x)))


def make_data(n=200, in_dim=10):
    """生成简单的二分类数据。"""
    torch.manual_seed(42)
    X = torch.randn(n, in_dim)
    # 标签由前两个特征决定
    y = (X[:, 0] + X[:, 1] > 0).long()
    return X, y


# ============================================================
# 二、训练函数（带实验记录）
# ============================================================

def train_and_log(lr=0.01, hid_dim=16, epochs=30, experiment_name="demo"):
    """训练模型并记录到 MLflow 和 TensorBoard。

    参数：
    - lr: 学习率
    - hid_dim: 隐藏层维度
    - epochs: 训练轮数
    - experiment_name: 实验名称
    """
    X, y = make_data()
    model = SimpleNet(in_dim=10, hid_dim=hid_dim, out_dim=2)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    # TensorBoard writer
    tb_writer = None
    tb_logdir = None
    if HAS_TB:
        tb_logdir = os.path.join(tempfile.gettempdir(), "tb_logs", experiment_name)
        tb_writer = SummaryWriter(tb_logdir)

    # --- MLflow 记录 ---
    mlflow_active = False
    if HAS_MLFLOW:
        mlflow.set_tracking_uri(f"file://{tempfile.gettempdir()}/mlruns")
        mlflow.set_experiment(experiment_name)
        mlflow.start_run()
        mlflow_active = True
        # 记录超参数
        mlflow.log_params({
            "lr": lr,
            "hid_dim": hid_dim,
            "epochs": epochs,
            "optimizer": "Adam",
        })

    print(f"\n[{experiment_name}] lr={lr}, hid_dim={hid_dim}, epochs={epochs}")
    print(f"  MLflow 记录: {'✅' if mlflow_active else '❌(未安装)'}")
    print(f"  TensorBoard 记录: {'✅' if tb_writer else '❌(未安装)'}")

    # 训练循环
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        logits = model(X)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()

        # 计算准确率
        model.eval()
        with torch.no_grad():
            acc = (model(X).argmax(1) == y).float().mean().item()

        # 记录指标
        if mlflow_active:
            mlflow.log_metric("loss", loss.item(), step=epoch)
            mlflow.log_metric("accuracy", acc, step=epoch)
        if tb_writer:
            tb_writer.add_scalar("Loss/train", loss.item(), epoch)
            tb_writer.add_scalar("Accuracy/train", acc, epoch)
            # 记录参数直方图
            if epoch % 10 == 0:
                tb_writer.add_histogram("fc1/weight", model.fc1.weight, epoch)

        if epoch % 10 == 0 or epoch == epochs - 1:
            print(f"  epoch {epoch:3d}: loss={loss.item():.4f}, acc={acc:.4f}")

    # 记录最终模型
    if mlflow_active:
        mlflow.log_metric("final_loss", loss.item())
        mlflow.log_metric("final_accuracy", acc)
        # 记录 PyTorch 模型
        mlflow.pytorch.log_model(model, "model")
        run_id = mlflow.active_run().info.run_id
        mlflow.end_run()
        print(f"  MLflow run_id: {run_id}")
        print(f"  MLflow 存储路径: {tempfile.gettempdir()}/mlruns")

    if tb_writer:
        tb_writer.add_graph(model, X[:1])
        tb_writer.close()
        print(f"  TensorBoard 日志路径: {tb_logdir}")
        print(f"  查看: tensorboard --logdir={tb_logdir}")

    return loss.item(), acc


# ============================================================
# 三、MLflow 实验对比演示
# ============================================================

def demo_experiment_comparison():
    """运行多组超参数实验，对比结果。"""
    print("=" * 60)
    print("三、多组超参数实验对比")
    print("=" * 60)

    configs = [
        {"lr": 0.001, "hid_dim": 8, "epochs": 20},
        {"lr": 0.01, "hid_dim": 16, "epochs": 20},
        {"lr": 0.05, "hid_dim": 32, "epochs": 20},
    ]

    results = []
    for i, cfg in enumerate(configs):
        exp_name = f"hparam_search_run{i}"
        loss, acc = train_and_log(
            lr=cfg["lr"],
            hid_dim=cfg["hid_dim"],
            epochs=cfg["epochs"],
            experiment_name=exp_name,
        )
        results.append((exp_name, cfg, loss, acc))

    print("\n--- 实验结果汇总 ---")
    print(f"{'实验名':<30} {'lr':<8} {'hid_dim':<10} {'final_loss':<12} {'final_acc'}")
    for name, cfg, loss, acc in results:
        print(f"{name:<30} {cfg['lr']:<8} {cfg['hid_dim']:<10} {loss:<12.4f} {acc:.4f}")

    print("\n💡 MLflow 优势：可在 UI 中横向对比多组实验的参数与指标")
    print("   启动 UI: mlflow ui --backend-store-uri file://" +
          f"{tempfile.gettempdir()}/mlruns")
    print()


# ============================================================
# 四、模拟实验管理（无第三方库时）
# ============================================================

def simulate_experiment_logging():
    """无 MLflow/TensorBoard 时，用简单日志模拟实验记录。"""
    print("=" * 60)
    print("四、模拟实验记录（无第三方依赖）")
    print("=" * 60)

    log_dir = os.path.join(tempfile.gettempdir(), "simple_ml_logs")
    os.makedirs(log_dir, exist_ok=True)

    X, y = make_data()
    model = SimpleNet(hid_dim=16)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    criterion = nn.CrossEntropyLoss()

    # 模拟实验记录：写 CSV 格式日志
    log_file = os.path.join(log_dir, "experiment_log.csv")
    with open(log_file, "w", encoding="utf-8") as f:
        f.write("epoch,loss,accuracy\n")
        for epoch in range(20):
            model.train()
            optimizer.zero_grad()
            loss = criterion(model(X), y)
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                acc = (model(X).argmax(1) == y).float().mean().item()
            f.write(f"{epoch},{loss.item():.6f},{acc:.6f}\n")
            if epoch % 5 == 0:
                print(f"  epoch {epoch}: loss={loss.item():.4f}, acc={acc:.4f}")

    print(f"\n✅ 实验日志已写入: {log_file}")
    print("   （实际项目推荐使用 MLflow/TensorBoard 获得完整可视化）")
    print()


# ============================================================
# 主程序
# ============================================================

def main():
    print("实验管理演示\n")
    print(f"MLflow 可用: {HAS_MLFLOW}")
    print(f"TensorBoard 可用: {HAS_TB}")

    if not HAS_MLFLOW:
        print("\n⚠️ 未安装 mlflow，MLflow 记录将跳过。安装: pip install mlflow")
    if not HAS_TB:
        print("⚠️ 未安装 tensorboard，TensorBoard 记录将跳过。安装: pip install tensorboard")

    # 运行单次实验
    print("\n" + "=" * 60)
    print("一、单次训练实验记录")
    print("=" * 60)
    train_and_log(lr=0.01, hid_dim=16, epochs=30, experiment_name="baseline")

    # 多组超参数对比
    demo_experiment_comparison()

    # 无第三方库时的模拟
    if not HAS_MLFLOW and not HAS_TB:
        simulate_experiment_logging()

    print("=" * 60)
    print("总结:")
    print("  - MLflow：记录参数/指标/模型，支持实验对比与模型注册")
    print("  - TensorBoard：实时可视化训练曲线、参数直方图、计算图")
    print("  - 实验管理让超参搜索可追溯、可复现、可对比")
    print("  - 两者可同时使用：MLflow 管实验元数据，TB 管训练细节可视化")
    print("=" * 60)


if __name__ == "__main__":
    main()
