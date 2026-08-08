"""模型服务化演示：用 FastAPI 封装模型推理，提供 REST 接口与批处理。

本脚本演示：
1. 定义一个小型模型并加载权重
2. 用 FastAPI 封装为 REST 服务（/health、/predict、/batch_predict）
3. 单条预测与批处理预测接口
4. 用 TestClient 自测接口（无 FastAPI 时打印提示并模拟）

运行：python 02-模型服务化.py
依赖：torch（必需），fastapi + httpx（可选，缺失时打印提示）
"""

import time
import torch
import torch.nn as nn
import torch.nn.functional as F

# FastAPI 为可选依赖
try:
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel
    HAS_FASTAPI = True
except ImportError:
    HAS_FASTAPI = False

# httpx 用于 TestClient（FastAPI 的 TestClient 依赖 httpx）
HAS_HTTPX = False
if HAS_FASTAPI:
    try:
        from fastapi.testclient import TestClient
        HAS_HTTPX = True
    except ImportError:
        HAS_HTTPX = False


# ============================================================
# 一、定义并初始化模型
# ============================================================

class Classifier(nn.Module):
    """小型分类模型，用于服务化演示。"""

    def __init__(self, in_dim=10, num_classes=3):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, 32)
        self.fc2 = nn.Linear(32, num_classes)

    def forward(self, x):
        return self.fc2(F.relu(self.fc1(x)))


def load_model():
    """加载模型（这里用随机初始化的模型演示，实际应加载训练好的权重）。"""
    model = Classifier(in_dim=10, num_classes=3)
    model.eval()
    return model


# ============================================================
# 二、构建 FastAPI 应用
# ============================================================

# 全局模型实例（模拟服务启动时加载模型到内存）
MODEL = load_model()


def create_app():
    """创建 FastAPI 应用，定义 REST 接口。

    接口设计：
    - GET  /health        健康检查
    - POST /predict       单条样本预测
    - POST /batch_predict 批量样本预测
    """
    app = FastAPI(title="模型推理服务", version="1.0.0")

    # --- 请求/响应数据模型 ---
    class PredictRequest(BaseModel):
        features: list[float]  # 单条样本的特征向量

    class PredictResponse(BaseModel):
        predicted_class: int
        probabilities: list[float]
        latency_ms: float

    class BatchPredictRequest(BaseModel):
        features_list: list[list[float]]  # 多条样本

    class BatchPredictResponse(BaseModel):
        predictions: list[PredictResponse]
        batch_size: int

    # --- 健康检查 ---
    @app.get("/health")
    def health():
        return {"status": "ok", "model_loaded": MODEL is not None}

    # --- 单条预测 ---
    @app.post("/predict", response_model=PredictResponse)
    def predict(req: PredictRequest):
        if len(req.features) != 10:
            raise HTTPException(status_code=400, detail="特征维度必须为 10")
        t0 = time.perf_counter()
        x = torch.tensor(req.features, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            logits = MODEL(x)
            probs = F.softmax(logits, dim=1)[0]
        pred = int(probs.argmax().item())
        latency = (time.perf_counter() - t0) * 1000
        return PredictResponse(
            predicted_class=pred,
            probabilities=probs.tolist(),
            latency_ms=round(latency, 4),
        )

    # --- 批量预测（利用批处理并行加速） ---
    @app.post("/batch_predict", response_model=BatchPredictResponse)
    def batch_predict(req: BatchPredictRequest):
        if len(req.features_list) == 0:
            raise HTTPException(status_code=400, detail="输入不能为空")
        for f in req.features_list:
            if len(f) != 10:
                raise HTTPException(status_code=400, detail="每条特征维度必须为 10")
        t0 = time.perf_counter()
        # 把多条样本堆叠为一个 batch，一次前向传播
        x = torch.tensor(req.features_list, dtype=torch.float32)
        with torch.no_grad():
            logits = MODEL(x)
            probs = F.softmax(logits, dim=1)
        preds = probs.argmax(dim=1).tolist()
        latency = (time.perf_counter() - t0) * 1000
        results = [
            PredictResponse(
                predicted_class=preds[i],
                probabilities=probs[i].tolist(),
                latency_ms=round(latency, 4),
            )
            for i in range(len(preds))
        ]
        return BatchPredictResponse(predictions=results, batch_size=len(preds))

    return app


# ============================================================
# 三、无 FastAPI 时的模拟演示
# ============================================================

def simulate_inference():
    """不依赖 FastAPI，直接模拟推理服务逻辑。"""
    print("--- 模拟推理服务（无 FastAPI） ---")
    model = load_model()

    # 模拟单条请求
    features = [0.1] * 10
    x = torch.tensor(features, dtype=torch.float32).unsqueeze(0)
    with torch.no_grad():
        logits = model(x)
        probs = F.softmax(logits, dim=1)[0]
    print(f"单条预测: 输入维度={len(features)}")
    print(f"  预测类别: {probs.argmax().item()}, 概率: {probs.tolist()}")

    # 模拟批量请求
    batch = [[0.1 * i] * 10 for i in range(1, 5)]
    x_batch = torch.tensor(batch, dtype=torch.float32)
    t0 = time.perf_counter()
    with torch.no_grad():
        logits = model(x_batch)
        probs = F.softmax(logits, dim=1)
    latency = (time.perf_counter() - t0) * 1000
    print(f"\n批量预测: batch_size={len(batch)}, 延迟={latency:.4f}ms")
    print(f"  预测类别: {probs.argmax(dim=1).tolist()}")

    # 对比单条循环 vs 批处理
    print("\n--- 批处理 vs 单条循环 延迟对比 ---")
    batch = [[float(i)] * 10 for i in range(64)]
    # 批处理
    x_batch = torch.tensor(batch, dtype=torch.float32)
    t0 = time.perf_counter()
    with torch.no_grad():
        model(x_batch)
    batch_time = (time.perf_counter() - t0) * 1000
    # 单条循环
    t0 = time.perf_counter()
    with torch.no_grad():
        for f in batch:
            model(torch.tensor(f, dtype=torch.float32).unsqueeze(0))
    loop_time = (time.perf_counter() - t0) * 1000
    print(f"  批处理 64 条: {batch_time:.4f} ms")
    print(f"  单条循环 64 次: {loop_time:.4f} ms")
    print(f"  批处理加速比: {loop_time / batch_time:.2f}x")


# ============================================================
# 主程序
# ============================================================

def main():
    print("模型服务化演示\n")
    print(f"FastAPI 可用: {HAS_FASTAPI}")
    print(f"httpx(TestClient) 可用: {HAS_HTTPX}")

    if not HAS_FASTAPI:
        print("\n⚠️ 未安装 fastapi，将使用模拟模式演示推理服务逻辑。")
        print("   安装命令: pip install fastapi 'httpx>=0.26' uvicorn")
        simulate_inference()
        print("\n" + "=" * 60)
        print("总结: 实际部署时安装 fastapi + uvicorn 即可运行 REST 服务")
        print("=" * 60)
        return

    # --- 有 FastAPI：创建应用并用 TestClient 测试 ---
    print("\n创建 FastAPI 应用...")
    app = create_app()

    # 打印路由信息
    print("已注册路由:")
    for route in app.routes:
        methods = getattr(route, "methods", None)
        path = getattr(route, "path", "")
        if methods:
            print(f"  {list(methods)} {path}")

    if not HAS_HTTPX:
        print("\n⚠️ 未安装 httpx，无法用 TestClient 自测。")
        print("   安装 httpx 后可自动测试接口。")
        print("   启动服务: uvicorn 02-模型服务化:app --reload")
        # 仍可演示模拟逻辑
        simulate_inference()
        return

    # 用 TestClient 测试接口（不发真实 HTTP，直接调用 ASGI）
    print("\n--- 用 TestClient 测试接口 ---")
    client = TestClient(app)

    # 测试健康检查
    resp = client.get("/health")
    print(f"\nGET /health → {resp.status_code}")
    print(f"  响应: {resp.json()}")

    # 测试单条预测
    resp = client.post("/predict", json={"features": [0.1] * 10})
    print(f"\nPOST /predict → {resp.status_code}")
    data = resp.json()
    print(f"  预测类别: {data['predicted_class']}")
    print(f"  概率: {data['probabilities']}")
    print(f"  延迟: {data['latency_ms']} ms")

    # 测试批量预测
    batch = {"features_list": [[0.1 * i] * 10 for i in range(1, 6)]}
    resp = client.post("/batch_predict", json=batch)
    print(f"\nPOST /batch_predict → {resp.status_code}")
    data = resp.json()
    print(f"  batch_size: {data['batch_size']}")
    for i, p in enumerate(data["predictions"]):
        print(f"  样本{i}: 类别={p['predicted_class']}, 延迟={p['latency_ms']}ms")

    # 测试错误输入
    resp = client.post("/predict", json={"features": [0.1] * 5})
    print(f"\nPOST /predict (错误维度) → {resp.status_code}")
    print(f"  错误信息: {resp.json()['detail']}")

    print("\n" + "=" * 60)
    print("总结:")
    print("  - FastAPI 用 Pydantic 模型定义请求/响应 schema")
    print("  - /health 健康检查、/predict 单条、/batch_predict 批处理")
    print("  - 批处理一次前向传播处理多条，比单条循环高效")
    print("  - 生产部署: uvicorn app:app --host 0.0.0.0 --port 8000")
    print("=" * 60)


if __name__ == "__main__":
    main()
