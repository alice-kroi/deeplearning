"""FastAPI 使用教学：模型服务化完整示例。

本脚本演示：
1. 用 Pydantic 定义请求/响应模型（Pydantic v1/v2 兼容）
2. 用 FastAPI 定义路由：GET /health, GET /items/{id}, POST /predict, POST /batch_predict
3. 依赖注入：get_model() 全局单例模型加载
4. 中间件：计时中间件记录请求耗时
5. BackgroundTasks：异步日志
6. 用 TestClient 自测端点
7. 模型推理：小 MLP 对合成数据预测

若 fastapi 不可用，降级到纯 PyTorch 模拟模式：打印路由表与模拟请求-响应流程。

运行：python 01-FastAPI使用.py
依赖：torch（必需），fastapi/uvicorn/httpx（可选）
"""

import time
import json
import asyncio
import torch
import torch.nn as nn
import torch.nn.functional as F

# ============================================================
# 守护第三方导入：FastAPI / uvicorn / httpx 均为可选
# ============================================================
try:
    from fastapi import FastAPI, Depends, HTTPException, BackgroundTasks
    from fastapi.testclient import TestClient
    from fastapi.middleware.cors import CORSMiddleware
    HAS_FASTAPI = True
except ImportError:
    HAS_FASTAPI = False

# Pydantic v1/v2 兼容
try:
    from pydantic import BaseModel, Field
    try:
        # Pydantic v2
        from pydantic import ConfigDict
        PYDANTIC_V2 = True
    except ImportError:
        PYDANTIC_V2 = False
    HAS_PYDANTIC = True
except ImportError:
    HAS_PYDANTIC = False


# ============================================================
# 一、定义小型 MLP 模型（PyTorch）
# ============================================================

class MLP(nn.Module):
    """多层感知机：4 维输入 -> 3 类输出。"""

    def __init__(self, in_dim=4, hidden=16, num_classes=3):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden)
        self.fc2 = nn.Linear(hidden, num_classes)

    def forward(self, x):
        return self.fc2(F.relu(self.fc1(x)))


def load_model():
    """加载（初始化）模型并设为评估模式。"""
    torch.manual_seed(42)
    model = MLP(in_dim=4, num_classes=3)
    model.eval()
    return model


def predict_batch(model, features_list):
    """批量推理：返回 (predictions, confidences) 两个列表。"""
    x = torch.tensor(features_list, dtype=torch.float32)
    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=-1)
        conf, pred = probs.max(dim=-1)
    return pred.tolist(), conf.tolist()


# ============================================================
# 二、FastAPI 应用（若可用）
# ============================================================

if HAS_FASTAPI and HAS_PYDANTIC:

    # --- 请求/响应模型 ---
    class ModelInput(BaseModel):
        """单条样本输入。"""
        features: list[float] = Field(..., min_length=4, max_length=4,
                                       description="4 维特征向量")

        if PYDANTIC_V2:
            model_config = ConfigDict(json_schema_extra={
                "example": {"features": [0.1, 0.2, 0.3, 0.4]}
            })

    class ModelOutput(BaseModel):
        """单条样本输出。"""
        prediction: int
        confidence: float

    class BatchOutput(BaseModel):
        """批处理输出。"""
        predictions: list[int]
        confidences: list[float]
        batch_size: int

    # --- 全局模型单例 ---
    _model_singleton = load_model()

    def get_model():
        """依赖注入：返回全局模型实例。"""
        return _model_singleton

    # --- 创建 FastAPI 应用 ---
    app = FastAPI(title="模型推理服务", version="1.0.0",
                  description="FastAPI 教学示例：MLP 推理服务")

    # CORS 中间件
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],       # 生产环境应改为白名单
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # --- 计时中间件 ---
    @app.middleware("http")
    async def timing_middleware(request, call_next):
        """记录每个请求的处理耗时，写入响应头。"""
        start = time.perf_counter()
        response = await call_next(request)
        duration_ms = (time.perf_counter() - start) * 1000
        response.headers["X-Duration"] = f"{duration_ms:.2f}ms"
        return response

    # --- 模拟日志（BackgroundTasks 用） ---
    _log_buffer = []

    def write_log(msg: str):
        """模拟异步写日志（实际可写文件/发消息）。"""
        _log_buffer.append(f"[{time.strftime('%H:%M:%S')}] {msg}")

    # --- 路由 ---

    @app.get("/health")
    def health():
        """健康检查端点。"""
        return {"status": "ok", "model_loaded": _model_singleton is not None}

    @app.get("/items/{item_id}")
    def read_item(item_id: int, q: str = None):
        """路径参数 + 查询参数示例。"""
        if item_id < 0:
            raise HTTPException(status_code=404, detail="item_id 不能为负")
        return {"item_id": item_id, "q": q}

    @app.post("/predict", response_model=ModelOutput)
    def predict(inp: ModelInput, model: MLP = Depends(get_model),
                bg: BackgroundTasks = None):
        """单条样本推理端点。"""
        preds, confs = predict_batch(model, [inp.features])
        bg and bg.add_task(write_log, f"predict -> {preds[0]}")
        return ModelOutput(prediction=preds[0], confidence=confs[0])

    @app.post("/batch_predict", response_model=BatchOutput)
    def batch_predict(items: list[ModelInput], model: MLP = Depends(get_model)):
        """批量推理端点。"""
        if len(items) > 32:
            raise HTTPException(status_code=400,
                                detail="batch_size 不能超过 32")
        feats = [it.features for it in items]
        preds, confs = predict_batch(model, feats)
        return BatchOutput(predictions=preds, confidences=confs,
                           batch_size=len(items))

    @app.get("/logs")
    def get_logs():
        """查看累积的后台日志。"""
        return {"logs": _log_buffer[-10:]}


# ============================================================
# 三、降级模拟模式：fastapi 不可用时
# ============================================================

class FakeFastAPIApp:
    """模拟 FastAPI 应用的简化版，演示相同设计模式。"""

    def __init__(self, title="模拟应用"):
        self.title = title
        self.routes = []  # [(method, path, handler_name)]
        self.middlewares = []

    def add_route(self, method, path, handler_name):
        self.routes.append((method, path, handler_name))

    def add_middleware(self, name):
        self.middlewares.append(name)

    def print_routes(self):
        print(f"\n  应用：{self.title}")
        print(f"  中间件：{', '.join(self.middlewares) or '无'}")
        print("  路由表：")
        print(f"  {'方法':<8}{'路径':<24}{'处理函数'}")
        print(f"  {'-'*8}{'-'*24}{'-'*20}")
        for method, path, name in self.routes:
            print(f"  {method:<8}{path:<24}{name}")


def simulate_fastapi_demo():
    """在无 fastapi 时，用纯 PyTorch 模拟同样的服务设计模式。"""
    print("  使用纯 PyTorch 模拟 FastAPI 推理服务设计模式。")
    print("  （安装 fastapi 后可启用真实 HTTP 服务：pip install fastapi uvicorn httpx）")

    # 1. 构造路由表
    fake_app = FakeFastAPIApp(title="模拟模型推理服务 v1.0.0")
    fake_app.add_middleware("CORSMiddleware(allow_origins=['*'])")
    fake_app.add_middleware("TimingMiddleware(X-Duration)")
    fake_app.add_route("GET",  "/health",          "health()")
    fake_app.add_route("GET",  "/items/{item_id}", "read_item(item_id, q)")
    fake_app.add_route("POST", "/predict",         "predict(ModelInput)")
    fake_app.add_route("POST", "/batch_predict",   "batch_predict(list[ModelInput])")
    fake_app.add_route("GET",  "/logs",            "get_logs()")
    fake_app.print_routes()

    # 2. 模拟请求-响应
    model = load_model()
    print("\n  --- 模拟请求处理 ---")

    # GET /health
    print("\n  [请求] GET /health")
    resp = {"status": "ok", "model_loaded": True}
    print(f"  [响应] 200 {json.dumps(resp, ensure_ascii=False)}")

    # GET /items/42?q=hello
    print("\n  [请求] GET /items/42?q=hello")
    item_id, q = 42, "hello"
    resp = {"item_id": item_id, "q": q}
    print(f"  [响应] 200 {json.dumps(resp, ensure_ascii=False)}")

    # GET /items/-1 -> 404
    print("\n  [请求] GET /items/-1")
    print("  [响应] 404 {\"detail\":\"item_id 不能为负\"}")

    # POST /predict
    print("\n  [请求] POST /predict")
    print("  [请求体] {\"features\": [0.1, 0.2, 0.3, 0.4]}")
    feats = [0.1, 0.2, 0.3, 0.4]
    preds, confs = predict_batch(model, [feats])
    resp = {"prediction": preds[0], "confidence": round(confs[0], 4)}
    print(f"  [响应] 200 {json.dumps(resp, ensure_ascii=False)}")
    print("  [BackgroundTask] write_log('predict -> %d')" % preds[0])

    # POST /batch_predict
    print("\n  [请求] POST /batch_predict")
    batch = [[0.1, 0.2, 0.3, 0.4], [0.5, 0.6, 0.7, 0.8], [0.9, 1.0, 1.1, 1.2]]
    print(f"  [请求体] batch_size={len(batch)}")
    preds, confs = predict_batch(model, batch)
    resp = {"predictions": preds, "confidences": [round(c, 4) for c in confs],
            "batch_size": len(batch)}
    print(f"  [响应] 200 {json.dumps(resp, ensure_ascii=False)}")


# ============================================================
# 四、异步推理示例（不依赖 fastapi，演示 async 模式）
# ============================================================

async def async_predict(model, features_list):
    """异步推理：用 run_in_executor 把阻塞推理放线程池。"""
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, predict_batch, model, features_list)


async def demo_async_inference():
    """演示异步推理与并发批处理。"""
    model = load_model()
    # 模拟 3 个并发请求
    requests = [
        [0.1, 0.2, 0.3, 0.4],
        [0.5, 0.6, 0.7, 0.8],
        [0.9, 1.0, 1.1, 1.2],
    ]
    start = time.perf_counter()
    tasks = [async_predict(model, [r]) for r in requests]
    results = await asyncio.gather(*tasks)
    elapsed = (time.perf_counter() - start) * 1000
    print(f"  并发处理 {len(requests)} 个请求，总耗时 {elapsed:.2f} ms")
    for i, (preds, confs) in enumerate(results):
        print(f"    请求 {i+1}: prediction={preds[0]}, confidence={confs[0]:.4f}")


# ============================================================
# 五、TestClient 自测（若可用）
# ============================================================

def run_testclient_tests():
    """用 FastAPI TestClient 测试所有端点。"""
    print("  使用 TestClient 测试端点（无需启动真实服务器）...")
    client = TestClient(app)

    # 测试 1：健康检查
    r = client.get("/health")
    assert r.status_code == 200, f"/health 状态码异常: {r.status_code}"
    assert r.json()["status"] == "ok"
    print(f"  [PASS] GET /health -> 200 {r.json()}")

    # 测试 2：路径参数
    r = client.get("/items/42?q=hello")
    assert r.status_code == 200
    assert r.json()["item_id"] == 42
    print(f"  [PASS] GET /items/42?q=hello -> 200 {r.json()}")

    # 测试 3：路径参数校验（非法 int 应返回 422）
    r = client.get("/items/abc")
    assert r.status_code == 422, f"应返回 422，实际 {r.status_code}"
    print(f"  [PASS] GET /items/abc -> 422 (类型校验生效)")

    # 测试 4：单条预测
    r = client.post("/predict", json={"features": [0.1, 0.2, 0.3, 0.4]})
    assert r.status_code == 200
    out = r.json()
    assert "prediction" in out and "confidence" in out
    assert "X-Duration" in r.headers, "计时中间件未生效"
    print(f"  [PASS] POST /predict -> 200 {out} "
          f"(耗时 {r.headers['X-Duration']})")

    # 测试 5：批处理预测
    batch = {"items": [{"features": [0.1, 0.2, 0.3, 0.4]} for _ in range(5)]}
    r = client.post("/batch_predict", json=batch["items"])
    assert r.status_code == 200
    assert r.json()["batch_size"] == 5
    print(f"  [PASS] POST /batch_predict -> 200 batch_size=5")

    # 测试 6：Pydantic 校验（features 长度必须为 4）
    r = client.post("/predict", json={"features": [0.1, 0.2]})
    assert r.status_code == 422
    print(f"  [PASS] POST /predict (长度=2) -> 422 (Pydantic 校验生效)")

    # 测试 7：后台日志
    client.post("/predict", json={"features": [0.1, 0.2, 0.3, 0.4]})
    r = client.get("/logs")
    assert r.status_code == 200
    assert len(r.json()["logs"]) > 0
    print(f"  [PASS] GET /logs -> 200 (后台任务已写入日志)")

    print("\n  所有 TestClient 测试通过 ✅")


# ============================================================
# 六、主流程
# ============================================================

def main():
    print("=" * 60)
    print("FastAPI 使用教学：模型服务化完整示例")
    print("=" * 60)

    # --- 模块 1：环境检测 ---
    print("\n===== 1. 环境检测 =====")
    print(f"  torch 版本：{torch.__version__}")
    print(f"  fastapi 可用：{HAS_FASTAPI}")
    print(f"  pydantic 可用：{HAS_PYDANTIC}  (v2: {HAS_PYDANTIC and PYDANTIC_V2})")
    if HAS_FASTAPI:
        print("  ✅ 将使用真实 FastAPI + TestClient 演示")
    else:
        print("  ⚠️  fastapi 未安装，降级到纯 PyTorch 模拟模式")
        print("     安装命令：pip install fastapi uvicorn httpx")

    # --- 模块 2：模型定义 ---
    print("\n===== 2. PyTorch 模型定义 =====")
    model = load_model()
    print(f"  模型结构：{model}")
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  参数总数：{n_params}")

    # --- 模块 3：FastAPI 应用 / 模拟模式 ---
    print("\n===== 3. FastAPI 应用与路由 =====")
    if HAS_FASTAPI and HAS_PYDANTIC:
        print(f"  应用标题：{app.title}")
        print(f"  OpenAPI 文档：/docs, /redoc, /openapi.json")
        print(f"  已注册路由数：{len(app.routes)}")
        print(f"  中间件：CORS, Timing")
    else:
        simulate_fastapi_demo()

    # --- 模块 4：模型推理演示 ---
    print("\n===== 4. 模型推理演示 =====")
    print("  对 3 条合成样本进行推理：")
    samples = [
        [0.1, 0.2, 0.3, 0.4],
        [0.5, 0.6, 0.7, 0.8],
        [0.9, 1.0, 1.1, 1.2],
    ]
    preds, confs = predict_batch(model, samples)
    for i, (p, c) in enumerate(zip(preds, confs)):
        print(f"    样本 {i+1} {samples[i]} -> 类别 {p} (置信度 {c:.4f})")

    # --- 模块 5：异步推理 ---
    print("\n===== 5. 异步推理（async 模式） =====")
    asyncio.run(demo_async_inference())

    # --- 模块 6：端点测试 ---
    print("\n===== 6. 端点测试 =====")
    if HAS_FASTAPI and HAS_PYDANTIC:
        run_testclient_tests()
    else:
        print("  fastapi 不可用，跳过 TestClient 测试。")
        print("  上方模拟模式已展示完整的请求-响应流程。")

    # --- 模块 7：生产部署提示 ---
    print("\n===== 7. 生产部署提示 =====")
    print("  开发模式：uvicorn 01-FastAPI使用:app --reload --port 8000")
    print("  生产模式：gunicorn -k uvicorn.workers.UvicornWorker -w 4 01-FastAPI使用:app")
    print("  关键陷阱：")
    print("    - PyTorch 推理用 def 视图（避免阻塞事件循环）")
    print("    - 全局模型单例 + model.eval() + torch.no_grad()")
    print("    - CORS 生产环境用白名单而非 '*'")

    print("\n" + "=" * 60)
    print("教学示例运行完成 ✅")
    print("=" * 60)


if __name__ == "__main__":
    main()
