import httpx
import asyncio
import json


BASE_URL = "http://127.0.0.1:8000"


async def call_predict(features: list[float]):
    async with httpx.AsyncClient(timeout=10.0) as client:
        resp = await client.post(f"{BASE_URL}/predict", json={"features": features})
        return resp.json()


async def call_health():
    async with httpx.AsyncClient(timeout=5.0) as client:
        resp = await client.get(f"{BASE_URL}/health")
        return resp.json()


async def call_batch(features_list: list[list[float]]):
    async with httpx.AsyncClient(timeout=10.0) as client:
        resp = await client.post(
            f"{BASE_URL}/api/v1/predict/batch",
            json={"features_list": features_list},
        )
        return resp.json()


async def run_client_demo():
    print("=" * 60)
    print("Client 演示（使用 httpx）")
    print("=" * 60)

    print("\n1. 健康检查:")
    try:
        health = await call_health()
        print(f"   {health}")
    except Exception as e:
        print(f"   服务未启动: {e}")
        print("   请先运行: python app.py")
        return

    print("\n2. 单样本预测:")
    result = await call_predict([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    print(f"   输入: [0.1, 0.2, ..., 1.0]")
    print(f"   结果: {result}")

    print("\n3. 批量预测:")
    batch = [[float(i) / 10] * 10 for i in range(5)]
    result = await call_batch(batch)
    print(f"   批量大小: {len(batch)}")
    print(f"   结果: {result}")

    print("\n4. 模型信息:")
    try:
        async with httpx.AsyncClient() as client:
            resp = await client.get(f"{BASE_URL}/info")
            print(f"   {resp.json()}")
    except Exception as e:
        print(f"   {e}")

    print("\n客户端要点：")
    print("  1. httpx 支持同步/异步两种调用方式")
    print("  2. asyncio.gather 可并发发送多个请求")
    print("  3. 异常处理：超时、连接失败、状态码检查")


if __name__ == "__main__":
    asyncio.run(run_client_demo())