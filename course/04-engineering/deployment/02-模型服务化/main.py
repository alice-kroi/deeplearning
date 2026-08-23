import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from model_server import run_model_server_demo


def main():
    print("=" * 60)
    print("课程：模型服务化 —— 代码演示")
    print("=" * 60)

    run_model_server_demo()

    print("\n" + "=" * 60)
    print("FastAPI 服务使用说明")
    print("=" * 60)
    print("""
启动服务:
  python app.py
  访问 http://127.0.0.1:8000/docs 查看 API

客户端调用:
  python client_demo.py

API 端点:
  GET  /health         健康检查
  POST /predict        单样本预测
  POST /api/v1/predict/batch  批量预测
  GET  /info           模型信息
""")


if __name__ == "__main__":
    main()