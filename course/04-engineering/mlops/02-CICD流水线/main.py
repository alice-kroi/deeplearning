import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pipeline import run_pipeline_demo
from model_export import run_model_export
from workflow_gen import run_workflow_gen


def main():
    print("=" * 60)
    print("课程：CI/CD 流水线 —— 代码演示")
    print("=" * 60)
    run_pipeline_demo()
    print()
    run_model_export()
    print()
    run_workflow_gen()
    print("\n" + "=" * 60)
    print("总结")
    print("=" * 60)
    print("""
CI/CD 流水线：
1. 构建: 代码→模型训练
2. 测试: 自动验证模型质量
3. 打包: 导出 ONNX/TorchScript
4. 部署: 自动推送到生产环境
""")


if __name__ == "__main__":
    main()