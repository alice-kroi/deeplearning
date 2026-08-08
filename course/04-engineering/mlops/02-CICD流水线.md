---
title: "CICD流水线"
module: "mlops"
stage: "engineering"
difficulty: "高级"
duration: "2.5小时"
prerequisites: ["实验管理基础", "Git基础", "模型训练与验证流程"]
learning_objectives:
  - "理解 ML CI/CD 与传统软件 CI/CD 的区别"
  - "使用配置文件驱动训练流程，保证可复现性"
  - "实现模型验证门禁（准确率阈值检查）"
  - "编写 GitHub Actions workflow yaml 定义 ML 流水线"
status: "未开始"
created_at: "2026-08-08"
---

# CICD流水线

> 难度：高级 | 时长：2.5小时 | 状态：未开始

## 学习目标

完成本课程后，你将能够：
1. 区分 ML CI/CD 与传统软件 CI/CD，说明 ML 流水线的额外环节
2. 使用 yaml/JSON 配置文件驱动训练脚本，实现配置与代码分离
3. 实现模型验证门禁，在准确率不达标时自动阻止合并与部署
4. 编写 GitHub Actions workflow yaml，定义从训练到导出的完整流水线

## 前置知识

- 实验管理基础（上一节）
- Git 版本控制与 Pull Request 流程
- 模型训练与验证流程

---

## 一、概念讲解

**CI/CD（Continuous Integration / Continuous Deployment）** 是软件工程的成熟实践：代码推送后自动运行测试、构建、部署。ML CI/CD 在此基础上增加了**模型训练、验证、导出、部署**等环节，因为 ML 系统不仅包含代码，还包含数据、模型与配置。

### 1.1 ML CI/CD 与传统 CI/CD 的区别

| 维度 | 传统软件 CI/CD | ML CI/CD |
|------|---------------|----------|
| 构建产物 | 可执行程序 / 包 | 模型权重 + 推理代码 |
| 测试 | 单元测试、集成测试 | 数据验证、模型精度门禁 |
| 触发条件 | 代码变更 | 代码变更 / 数据变更 / 定时重训练 |
| 部署对象 | 服务 / 应用 | 模型服务 / 推理引擎 |
| 回滚 | 回退代码版本 | 回退模型版本（模型注册表） |

### 1.2 配置驱动训练

将超参数、模型结构、数据路径等配置抽离为独立的 yaml 文件，训练脚本读取配置执行。好处：
- **可复现**：同一配置 + 同一代码 = 同一结果
- **可对比**：不同配置对应不同实验
- **版本化**：配置文件纳入 Git 管理，每次变更有记录

### 1.3 ML 流水线阶段

一条典型的 ML CI/CD 流水线包含：

```
代码推送 → Lint → 单元测试 → 训练 → 模型验证(门禁) → 导出 → 部署
                                                       ↓ 失败
                                                    阻止合并
```

- **Lint**：代码风格检查
- **单元测试**：测试数据处理、模型前向传播等组件
- **训练**：配置驱动的模型训练
- **验证门禁**：准确率达到阈值才放行
- **导出**：导出 ONNX / TorchScript 供部署
- **部署**：部署到预发布或生产环境

---

## 二、数学原理

CI/CD 流水线无复杂数学，但验证门禁涉及统计假设检验的概念。

### 模型验证门禁

门禁的核心是判断模型精度是否"真正"达标，而非偶然波动。设阈值为 $\theta$，模型在验证集上的准确率为 $\hat{p}$：

$$
\text{门禁通过} \iff \hat{p} \geq \theta
$$

但单次验证的 $\hat{p}$ 受验证集采样影响。更严谨的做法是用置信区间：

$$
\hat{p} \pm z_{\alpha/2} \sqrt{\frac{\hat{p}(1-\hat{p})}{n}}
$$

其中 $n$ 为验证集大小，$z_{\alpha/2}$ 为标准正态分位数。当 $n$ 较小时，置信区间宽，门禁应设保守（用下界 $\hat{p} - z\sigma$ 与 $\theta$ 比较），避免噪声导致的误判。

---

## 三、代码实现

完整代码见 `02-CICD流水线.py`。关键片段如下。

**配置驱动训练**：

```python
# config.yaml 的字典表示
DEFAULT_CONFIG = {
    "model": {"in_dim": 10, "hid_dim": 16, "out_dim": 2},
    "training": {"lr": 0.01, "epochs": 25, "batch_size": 32},
    "data": {"n_samples": 200, "seed": 42},
    "validation": {"min_accuracy": 0.80},  # CI 门禁阈值
    "export": {"onnx": True, "torchscript": True},
}

def train_model(config):
    cfg = config["model"]
    model = SimpleClassifier(cfg["in_dim"], cfg["hid_dim"], cfg["out_dim"])
    # ... 用 config["training"] 的参数训练 ...
    return model
```

**验证门禁**：

```python
def validate_model(model, X, y, min_accuracy):
    with torch.no_grad():
        acc = (model(X).argmax(1) == y).float().mean().item()
    passed = acc >= min_accuracy
    if not passed:
        print(f"⛔ CI 失败: acc={acc:.4f} < 阈值 {min_accuracy}")
    return passed
```

**GitHub Actions workflow**（生成的 yaml 片段）：

```yaml
# .github/workflows/ml-pipeline.yml
name: ML Pipeline
on:
  push:
    branches: [main]
    paths: ['src/**', 'config/**']
jobs:
  train-and-validate:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with: {python-version: '3.11'}
      - name: Install dependencies
        run: pip install -r requirements.txt
      - name: Lint
        run: flake8 src/
      - name: Unit tests
        run: pytest tests/ -v
      - name: Train model
        run: python src/train.py --config config/model.yaml
      - name: Validate model
        run: python src/validate.py --threshold 0.85
      - name: Export model
        run: python src/export.py --format onnx
      - uses: actions/upload-artifact@v4
        with: {name: model-artifacts, path: outputs/}
```

**代码讲解**：
- 配置字典集中管理所有超参，训练脚本仅作为"执行引擎"，实现配置与代码解耦。
- `validate_model` 返回布尔值，CI 据此决定是否放行，未通过则流水线中断。
- GitHub Actions workflow 用 `on.push.paths` 限定触发条件，避免无关变更触发训练。
- `upload-artifact` 将导出的模型作为 CI 工件保存，供部署 job 下载使用。

---

## 四、可视化说明

```
ML CI/CD 流水线（GitHub Actions）：

  push 到 main 分支
        │
        ▼
  ┌─────────────────────────────────────────────┐
  │ Job: train-and-validate (ubuntu-latest)      │
  │                                              │
  │  [1] checkout 代码                            │
  │  [2] setup Python + 安装依赖                  │
  │  [3] Lint (flake8)                           │
  │  [4] Unit tests (pytest)                     │
  │  [5] Train (python train.py --config ...)    │
  │  [6] Validate (accuracy >= 0.85 ?)           │
  │       ├─ 通过 → 继续                          │
  │       └─ 失败 → ⛔ 中断，阻止合并              │
  │  [7] Export (ONNX / TorchScript)             │
  │  [8] upload-artifact (模型工件)               │
  └─────────────────────────────────────────────┘
        │ (仅 main 分支)
        ▼
  ┌─────────────────────────────────────────────┐
  │ Job: deploy                                  │
  │  [1] download-artifact                       │
  │  [2] 部署到 staging/production                │
  └─────────────────────────────────────────────┘

配置驱动训练：
  config.yaml ──→ train.py ──→ model.pt + metrics.json
       ↑                            ↑
    Git 版本化                   MLflow 记录
```

---

## 五、常见问题与陷阱

1. **训练在 CI 中不可复现**：未固定随机种子、未锁依赖版本（requirements.txt 无版本号），导致同一配置训练出不同结果。应固定 `seed` 并用 `pip freeze` 锁版本。
2. **门禁阈值设置不合理**：阈值过高导致 CI 频繁失败，过低则放过劣质模型。应根据历史实验的指标分布合理设置，并考虑验证集大小的影响。
3. **CI 训练时间过长**：在 CI 中跑完整训练耗时且昂贵。可用小规模数据做 smoke test（快速验证流程通畅），完整训练放在夜间定时任务或专用 runner。
4. **模型工件未版本化**：仅靠 Git 管理模型权重不现实（二进制大文件）。应用 MLflow Model Registry 或 DVC 管理模型版本，CI 中只记录 run_id。

---

## 六、实践练习

1. **配置驱动训练**（🟢入门）：将本节代码的配置保存为 `config.yaml`，编写训练脚本读取 yaml 并训练，修改配置验证结果变化。
2. **验证门禁实现**（🟡进阶）：在训练脚本中加入验证门禁逻辑，故意设置一个高阈值（如 0.99）使门禁失败，观察 CI 如何阻止流程。
3. **GitHub Actions 实践**（🔴高级）：为本项目创建真实的 `.github/workflows/ml-pipeline.yml`，推送到 GitHub 仓库，观察 Actions 自动运行训练与验证，尝试通过/失败两种场景。

---

## 七、小结

本节核心要点：
- ML CI/CD 在传统 CI/CD 基础上增加训练、验证门禁、模型导出环节
- 配置驱动训练（yaml）实现配置与代码分离，保证可复现
- 验证门禁用准确率阈值控制模型质量，未达标则阻止合并/部署
- GitHub Actions 用 yaml 定义流水线，模型工件通过 artifact 传递

---

## 八、扩展阅读

- 📖 **文档**：[GitHub Actions 文档](https://docs.github.com/zh/actions) - 官方 CI/CD 指南
- 🔗 **资源**：[DVC (Data Version Control)](https://dvc.org/) - 数据与模型版本管理
- 🔗 **资源**：[Kubeflow Pipelines](https://www.kubeflow.org/docs/components/pipelines/) - Kubernetes 上的 ML 流水线
- ➡️ **下一节**：[模型监控](./03-模型监控.md)
