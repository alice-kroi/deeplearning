from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.testclient import TestClient
from routes import router
from middleware import TimingMiddleware, LoggingMiddleware, RateLimitMiddleware
from services import get_model, train_model
import json


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("[启动] 正在加载模型...")
    model = get_model()
    print(f"[启动] 模型已加载: {type(model).__name__}")
    yield
    print("[关闭] 服务已关闭")


def create_app() -> FastAPI:
    app = FastAPI(
        title="FastAPI 模型推理服务",
        description="课程01：FastAPI 使用 - Pydantic校验、依赖注入、中间件、后台任务、PyTorch推理",
        version="1.0.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.add_middleware(TimingMiddleware)
    app.add_middleware(LoggingMiddleware)
    app.add_middleware(RateLimitMiddleware, max_requests=20, window_seconds=1.0)

    app.include_router(router, prefix="/api")

    return app


def run_demo():
    app = create_app()
    client = TestClient(app)

    print("=" * 60)
    print("课程01：FastAPI 使用 - 演示程序")
    print("=" * 60)

    print("\n[1] 健康检查")
    resp = client.get("/api/health")
    print(f"    状态: {resp.status_code}, 响应: {resp.json()}")

    print("\n[2] GET 路径参数 + 查询参数")
    resp = client.get("/api/items/42?q=hello")
    print(f"    状态: {resp.status_code}, 响应: {resp.json()}")

    print("\n[3] GET 无效ID（触发404）")
    resp = client.get("/api/items/-1")
    print(f"    状态: {resp.status_code}, 响应: {resp.json()}")

    print("\n[4] POST 单条推理")
    payload = {"features": [0.1, 0.2, 0.3, 0.4], "label": "cat"}
    resp = client.post("/api/predict", json=payload)
    print(f"    状态: {resp.status_code}, 响应: {json.dumps(resp.json(), indent=2, ensure_ascii=False)}")

    print("\n[5] POST 无效输入（触发422校验失败）")
    resp = client.post("/api/predict", json={"features": [0.1, 0.2]})
    print(f"    状态: {resp.status_code}, 响应: {resp.json()}")

    print("\n[6] POST 批量推理")
    payload = {
        "items": [
            {"features": [0.1, 0.2, 0.3, 0.4]},
            {"features": [1.0, 2.0, 3.0, 4.0]},
            {"features": [-0.5, 0.5, -1.0, 1.0]},
        ]
    }
    resp = client.post("/api/batch_predict", json=payload)
    print(f"    状态: {resp.status_code}")
    data = resp.json()
    for i, r in enumerate(data["results"]):
        print(f"    样本{i+1}: 预测={r['prediction']}, 置信度={r['confidence']:.4f}")
    print(f"    总耗时: {data['total_time_ms']:.2f}ms")

    print("\n[7] POST 训练模型")
    resp = client.post("/api/train", json={"epochs": 20, "learning_rate": 0.01})
    print(f"    状态: {resp.status_code}, 响应: {json.dumps(resp.json(), indent=2, ensure_ascii=False)}")

    print("\n[8] GET 流式响应（前10个数字）")
    with client.stream("GET", "/api/stream?start=1&end=10&delay=0.01") as stream:
        content = stream.read().decode()
        print(f"    状态: {stream.status_code}")
        print(f"    内容: {content.strip()}")

    print("\n[9] POST 创建物品")
    resp = client.post("/api/items", json={"name": "测试物品", "price": 99.9})
    print(f"    状态: {resp.status_code}, 响应: {resp.json()}")

    print("\n[10] 中间件响应头示例")
    resp = client.get("/api/health")
    print(f"    X-Process-Time: {resp.headers.get('X-Process-Time', 'N/A')}")

    print("\n" + "=" * 60)
    print("所有演示完成！")
    print("提示：运行 uvicorn main:app --reload 启动服务后访问 /docs")
    print("=" * 60)


if __name__ == "__main__":
    run_demo()