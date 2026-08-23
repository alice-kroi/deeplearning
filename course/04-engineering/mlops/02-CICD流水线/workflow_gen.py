import json
import os


def generate_github_actions_workflow(
    model_name: str = "my-model",
    python_version: str = "3.10",
    trigger_on: str = "push",
    runs_on: str = "ubuntu-latest",
) -> str:
    workflow = f"""name: CI/CD - {model_name}

on:
  {trigger_on}:
    branches: [ main ]
  pull_request:
    branches: [ main ]

jobs:
  train-and-eval:
    runs-on: {runs_on}
    steps:
      - uses: actions/checkout@v4

      - name: 设置 Python
        uses: actions/setup-python@v5
        with:
          python-version: '{python_version}'

      - name: 安装依赖
        run: |
          pip install torch numpy pytest

      - name: 运行测试
        run: |
          python -m pytest tests/ -v

      - name: 训练模型
        run: |
          python train.py

      - name: 评估模型
        run: |
          python evaluate.py

      - name: 导出模型
        run: |
          python export.py

      - name: 上传产物
        uses: actions/upload-artifact@v4
        with:
          name: model-artifacts
          path: artifacts/

  deploy:
    needs: train-and-eval
    runs-on: {runs_on}
    if: github.ref == 'refs/heads/main'
    steps:
      - uses: actions/download-artifact@v4
        with:
          name: model-artifacts

      - name: 部署到生产
        run: |
          echo "部署模型 {model_name} 到生产环境"
"""
    return workflow


def save_workflow(output_path: str, **kwargs):
    content = generate_github_actions_workflow(**kwargs)
    os.makedirs(os.path.dirname(output_path), exist_ok=True) if os.path.dirname(output_path) else None
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(content)
    print(f"GitHub Actions 工作流已生成: {output_path}")
    return content


def run_workflow_gen():
    print("=" * 60)
    print("GitHub Actions 工作流生成器")
    print("=" * 60)

    workflow = generate_github_actions_workflow(
        model_name="demo-model",
        python_version="3.10",
    )
    print(f"\n工作流长度: {len(workflow)} 字符")
    print("\n工作流预览（前 20 行）:")
    for i, line in enumerate(workflow.split("\n")[:20]):
        print(f"  {line}")

    print("\nCI/CD 最佳实践：")
    print("  1. 触发: push / PR / schedule")
    print("  2. 阶段: 测试 → 训练 → 评估 → 部署")
    print("  3. 制品: 模型权重、评估报告")
    print("  4. 条件: main 分支自动部署")


if __name__ == "__main__":
    run_workflow_gen()