"""CI/CD 流水线演示：配置驱动训练、模型验证、GitHub Actions workflow 生成。

本脚本演示 ML CI/CD 的核心概念：
1. 配置驱动的训练脚本（config 字典 / yaml 结构）
2. 模型验证门禁（accuracy 阈值检查）
3. 生成 GitHub Actions workflow yaml
4. 模拟 CI 流水线各阶段（lint → train → test → validate → export）

运行：python 02-CICD流水线.py
依赖：torch（必需），pyyaml（可选，缺失时用内置字典配置）
"""

import os
import json
import tempfile

import torch
import torch.nn as nn
import torch.nn.functional as F

# PyYAML 为可选依赖（用于生成/解析 yaml 配置）
try:
    import yaml
    HAS_YAML = True
except ImportError:
    HAS_YAML = False


# ============================================================
# 一、配置定义（模拟 yaml 配置文件的结构）
# ============================================================

# 这就是 config.yaml 的 Python 字典表示
DEFAULT_CONFIG = {
    "model": {
        "name": "SimpleClassifier",
        "in_dim": 10,
        "hid_dim": 16,
        "out_dim": 2,
    },
    "training": {
        "lr": 0.01,
        "epochs": 25,
        "batch_size": 32,
        "optimizer": "adam",
    },
    "data": {
        "n_samples": 200,
        "seed": 42,
    },
    "validation": {
        "min_accuracy": 0.80,  # CI 门禁阈值
    },
    "export": {
        "onnx": True,
        "torchscript": True,
    },
}


def save_config_as_yaml(config, path):
    """将配置保存为 yaml 文件（若 PyYAML 可用）。"""
    if HAS_YAML:
        with open(path, "w", encoding="utf-8") as f:
            yaml.dump(config, f, default_flow_style=False, allow_unicode=True)
        print(f"✅ 配置已保存为 yaml: {path}")
    else:
        # 无 PyYAML 时保存为 JSON（格式不同但结构等价）
        with open(path, "w", encoding="utf-8") as f:
            json.dump(config, f, indent=2, ensure_ascii=False)
        print(f"✅ 配置已保存为 json（未安装 pyyaml）: {path}")


# ============================================================
# 二、模型定义与训练
# ============================================================

class SimpleClassifier(nn.Module):
    def __init__(self, in_dim, hid_dim, out_dim):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hid_dim)
        self.fc2 = nn.Linear(hid_dim, out_dim)

    def forward(self, x):
        return self.fc2(F.relu(self.fc1(x)))


def make_data(n_samples, in_dim, seed):
    """生成二分类数据。"""
    torch.manual_seed(seed)
    X = torch.randn(n_samples, in_dim)
    y = (X[:, 0] + X[:, 1] > 0).long()
    return X, y


def train_model(config):
    """根据配置训练模型。"""
    cfg_model = config["model"]
    cfg_train = config["training"]
    cfg_data = config["data"]

    model = SimpleClassifier(
        cfg_model["in_dim"], cfg_model["hid_dim"], cfg_model["out_dim"]
    )
    X, y = make_data(cfg_data["n_samples"], cfg_model["in_dim"], cfg_data["seed"])

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg_train["lr"])
    criterion = nn.CrossEntropyLoss()

    print(f"  训练配置: lr={cfg_train['lr']}, epochs={cfg_train['epochs']}")
    for epoch in range(cfg_train["epochs"]):
        model.train()
        optimizer.zero_grad()
        loss = criterion(model(X), y)
        loss.backward()
        optimizer.step()

        if epoch % 10 == 0 or epoch == cfg_train["epochs"] - 1:
            model.eval()
            with torch.no_grad():
                acc = (model(X).argmax(1) == y).float().mean().item()
            print(f"    epoch {epoch}: loss={loss.item():.4f}, acc={acc:.4f}")

    return model, X, y


# ============================================================
# 三、模型验证（CI 门禁）
# ============================================================

def validate_model(model, X, y, min_accuracy):
    """验证模型是否达到准确率阈值（CI 门禁检查）。"""
    model.eval()
    with torch.no_grad():
        acc = (model(X).argmax(1) == y).float().mean().item()
    passed = acc >= min_accuracy
    status = "✅ 通过" if passed else "❌ 失败"
    print(f"  验证: accuracy={acc:.4f}, 阈值={min_accuracy} → {status}")
    return passed, acc


def test_model(model, X, y):
    """单元测试式验证：检查输出形状、数值合法性。"""
    print("  运行模型测试...")
    with torch.no_grad():
        out = model(X)
    # 断言输出形状
    assert out.shape == (X.shape[0], 2), f"输出形状错误: {out.shape}"
    # 断言无 NaN
    assert not torch.isnan(out).any(), "输出含 NaN"
    # 断言概率和为 1
    probs = F.softmax(out, dim=1)
    assert torch.allclose(probs.sum(dim=1), torch.ones(X.shape[0]), atol=1e-5)
    print("    ✅ 输出形状正确、无 NaN、概率合法")
    return True


# ============================================================
# 四、GitHub Actions Workflow 生成
# ============================================================

GITHUB_ACTIONS_WORKFLOW = """\
# .github/workflows/ml-pipeline.yml
# ML CI/CD 流水线：代码推送时自动训练、验证、导出模型
name: ML Pipeline

on:
  push:
    branches: [main, develop]
    paths:
      - 'src/**'          # 源码变更触发
      - 'config/**'       # 配置变更触发
      - 'tests/**'        # 测试变更触发
  pull_request:
    branches: [main]

jobs:
  train-and-validate:
    runs-on: ubuntu-latest
    steps:
      # 1. 检出代码
      - uses: actions/checkout@v4

      # 2. 设置 Python 环境
      - uses: actions/setup-python@v5
        with:
          python-version: '3.11'

      # 3. 安装依赖（利用缓存加速）
      - name: Install dependencies
        run: |
          pip install --upgrade pip
          pip install -r requirements.txt

      # 4. 代码检查（Lint）
      - name: Lint
        run: |
          pip install flake8
          flake8 src/ --max-line-length=100

      # 5. 单元测试
      - name: Unit tests
        run: pytest tests/ -v

      # 6. 训练模型（配置驱动）
      - name: Train model
        run: python src/train.py --config config/model.yaml

      # 7. 验证模型（准确率门禁）
      - name: Validate model
        run: python src/validate.py --threshold 0.85

      # 8. 导出模型（ONNX）
      - name: Export model
        run: python src/export.py --format onnx

      # 9. 上传模型工件
      - uses: actions/upload-artifact@v4
        with:
          name: model-artifacts
          path: outputs/

  deploy:
    # 仅 main 分支且验证通过后部署
    needs: train-and-validate
    if: github.ref == 'refs/heads/main'
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - name: Download model artifact
        uses: actions/download-artifact@v4
        with:
          name: model-artifacts
          path: outputs/
      - name: Deploy to staging
        run: |
          echo "部署模型到预发布环境..."
          python src/deploy.py --env staging
"""


def save_workflow_yaml(path):
    """保存 GitHub Actions workflow yaml 文件。"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(GITHUB_ACTIONS_WORKFLOW)
    print(f"✅ GitHub Actions workflow 已保存: {path}")


# ============================================================
# 五、模拟完整 CI 流水线
# ============================================================

def run_ci_pipeline():
    """模拟运行完整的 ML CI/CD 流水线。"""
    print("=" * 60)
    print("运行 ML CI/CD 流水线模拟")
    print("=" * 60)

    config = DEFAULT_CONFIG.copy()
    tmpdir = tempfile.mkdtemp()

    # Stage 1: 配置检查
    print("\n[1/6] 📋 配置检查 (Lint Config)")
    save_config_as_yaml(config, os.path.join(tmpdir, "config.yaml"))
    assert "model" in config and "training" in config, "配置缺失必要字段"
    print("  ✅ 配置结构合法")

    # Stage 2: 单元测试
    print("\n[2/6] 🧪 单元测试 (Unit Tests)")
    # 用小数据快速验证模型可实例化、前向传播无错
    test_model_cfg = config["model"]
    probe_model = SimpleClassifier(
        test_model_cfg["in_dim"], test_model_cfg["hid_dim"], test_model_cfg["out_dim"]
    )
    test_input = torch.randn(4, test_model_cfg["in_dim"])
    with torch.no_grad():
        test_out = probe_model(test_input)
    assert test_out.shape == (4, test_model_cfg["out_dim"])
    print("  ✅ 模型实例化与前向传播测试通过")

    # Stage 3: 训练
    print("\n[3/6] 🏋️ 训练模型 (Train)")
    model, X, y = train_model(config)

    # Stage 4: 模型测试
    print("\n[4/6] 🔍 模型测试 (Model Tests)")
    test_model(model, X, y)

    # Stage 5: 验证门禁
    print("\n[5/6] 🚦 验证门禁 (Validate Gate)")
    passed, acc = validate_model(model, X, y, config["validation"]["min_accuracy"])
    if not passed:
        print("  ⛔ CI 失败：模型未达到准确率阈值，阻止合并/部署")
        return False

    # Stage 6: 导出模型
    print("\n[6/6] 📦 导出模型 (Export)")
    if config["export"]["onnx"]:
        onnx_path = os.path.join(tmpdir, "model.onnx")
        model.eval()
        onnx_kwargs = dict(
            input_names=["input"], output_names=["output"],
            opset_version=14,
        )
        try:
            torch.onnx.export(
                model, torch.randn(1, config["model"]["in_dim"]), onnx_path,
                **onnx_kwargs,
            )
        except (ModuleNotFoundError, ImportError):
            # 回退到传统导出器（不依赖 onnxscript）
            torch.onnx.export(
                model, torch.randn(1, config["model"]["in_dim"]), onnx_path,
                dynamo=False, **onnx_kwargs,
            )
        print(f"  ✅ ONNX 导出: {onnx_path} ({os.path.getsize(onnx_path)} 字节)")
    if config["export"]["torchscript"]:
        ts_path = os.path.join(tmpdir, "model.pt")
        scripted = torch.jit.script(model)
        scripted.save(ts_path)
        print(f"  ✅ TorchScript 导出: {ts_path} ({os.path.getsize(ts_path)} 字节)")

    # 生成 workflow yaml
    workflow_path = os.path.join(tmpdir, "ml-pipeline.yml")
    save_workflow_yaml(workflow_path)

    print("\n" + "=" * 60)
    print("✅ CI 流水线全部通过！模型可用于部署")
    print("=" * 60)
    return True


# ============================================================
# 主程序
# ============================================================

if __name__ == "__main__":
    print("CI/CD 流水线演示\n")
    print(f"PyYAML 可用: {HAS_YAML}")
    if not HAS_YAML:
        print("⚠️ 未安装 pyyaml，配置将以 JSON 格式保存。安装: pip install pyyaml")

    # 运行完整 CI 流水线模拟
    run_ci_pipeline()

    print("\n" + "=" * 60)
    print("总结:")
    print("  - ML CI/CD = 传统 CI/CD + 模型训练/验证/导出")
    print("  - 配置驱动训练：用 yaml 定义超参，保证可复现")
    print("  - 验证门禁：模型达标才允许合并/部署")
    print("  - GitHub Actions 用 yaml 定义流水线，自动触发")
    print("  - 模型工件（onnx/pt）作为 CI artifact 上传，供部署阶段使用")
    print("=" * 60)
