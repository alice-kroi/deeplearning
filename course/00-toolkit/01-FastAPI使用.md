---
title: "FastAPI 使用"
module: "toolkit"
stage: "toolkit"
difficulty: "入门-进阶"
duration: "3小时"
prerequisites: ["Python 基础", "HTTP 协议基本概念", "PyTorch 基础"]
learning_objectives:
  - "理解 FastAPI 的核心特性与异步编程模型，能区别 ASGI 与 WSGI"
  - "掌握路由、路径参数、Pydantic 请求体校验、依赖注入与中间件"
  - "能用 FastAPI 将 PyTorch 模型封装为生产级推理服务，并了解常见陷阱"
status: "未开始"
created_at: "2026-08-08"
---

# FastAPI 使用

> 难度：入门-进阶 | 时长：3小时 | 状态：未开始

## 学习目标

完成本课程后，你将能够：
1. 使用 FastAPI 编写带类型注解的 RESTful 接口，并自动生成 OpenAPI 文档
2. 运用 Pydantic 模型进行请求/响应校验，使用依赖注入与中间件组织业务逻辑
3. 将 PyTorch 模型封装为异步推理服务，处理单条/批处理请求并规避常见生产陷阱

## 前置知识

- Python 3.8+ 基础语法、类型注解（typing）
- HTTP 方法（GET/POST）与状态码概念
- PyTorch 模型定义与 `model.eval()` 推理流程
- 了解 JSON 序列化

---

## 一、概念讲解

FastAPI 是一个基于 Python 类型注解的现代 Web 框架，由 Sebastián Ramírez 于 2018 年创建。它构建在 Starlette（ASGI 框架）和 Pydantic（数据校验库）之上，核心特点是：**异步原生、类型驱动、自动文档、性能优异**。

与传统 Flask 相比，FastAPI 的核心差异在于：

| 维度 | Flask | FastAPI |
|------|-------|---------|
| 协议 | WSGI（同步） | ASGI（异步原生） |
| 类型注解 | 可选，不影响行为 | 强约束，驱动校验与文档 |
| 请求校验 | 手写或用扩展 | Pydantic 自动校验 |
| API 文档 | 需第三方扩展 | 内置 Swagger / ReDoc |
| 性能 | 中等 | 接近 NodeJS / Go |
| 异步 | 需 async 视图但生态弱 | 原生 async/await |

### 1.1 路由与路径参数

FastAPI 通过装饰器注册路由，路径参数与查询参数直接通过函数签名声明：

```python
from fastapi import FastAPI

app = FastAPI(title="demo")

@app.get("/")                       # 路径参数
def root():
    return {"msg": "hello"}

@app.get("/items/{item_id}")        # 路径参数 item_id 自动转为 int
def read_item(item_id: int, q: str | None = None):  # q 为可选查询参数
    return {"item_id": item_id, "q": q}
```

要点：
- 路径参数 `/items/{item_id}` 中的 `item_id` 类型由函数注解决定（`int` 会自动校验并转换，非法值返回 422）
- 查询参数 `q: str | None = None` 表示可选，未传时为 `None`
- 装饰器：`@app.get / @app.post / @app.put / @app.delete / @app.patch`

### 1.2 请求体与 Pydantic 模型

请求体通过继承 `pydantic.BaseModel` 定义，FastAPI 自动校验字段类型、约束并转换：

```python
from pydantic import BaseModel, Field
from typing import Literal

class ModelInput(BaseModel):
    features: list[float] = Field(..., min_length=1, max_length=10)
    label: Literal["cat", "dog"] = "cat"

class ModelOutput(BaseModel):
    prediction: int
    confidence: float

@app.post("/predict", response_model=ModelOutput)
def predict(inp: ModelInput) -> ModelOutput:
    return ModelOutput(prediction=1, confidence=0.92)
```

- `Field(..., min_length=1)` 第一个参数 `...` 表示必填，可设默认值
- `response_model=ModelOutput` 限定响应结构，自动过滤未声明字段
- 支持嵌套模型：字段类型可以是另一个 `BaseModel` 或 `list[Model]`
- Pydantic v2 使用 Rust 内核（pydantic-core），校验速度比 v1 快 5-50 倍

### 1.3 异步与依赖注入

FastAPI 视图函数可以是 `def`（同步，跑在线程池）或 `async def`（协程，事件循环内执行）。**关键原则：阻塞型 IO 必须用同步函数或 `run_in_threadpool`，避免阻塞事件循环。**

依赖注入通过 `Depends` 实现，常用于复用鉴权、数据库会话、模型加载：

```python
from fastapi import Depends

_model = load_model()  # 全局单例

def get_model():
    return _model

@app.post("/predict")
def predict(inp: ModelInput, model = Depends(get_model)):
    ...
```

- `Depends` 会自动解析依赖图，支持嵌套依赖
- 可用 `yield` 依赖做资源清理（如数据库会话关闭）
- 依赖可按子依赖解析顺序执行，支持缓存同一请求内的依赖结果

### 1.4 中间件、CORS、异常处理与后台任务

```python
from fastapi import BackgroundTasks, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import time

@app.middleware("http")
async def timing_middleware(request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    response.headers["X-Process-Time"] = f"{time.perf_counter()-start:.4f}"
    return response

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],          # 生产环境应限制为白名单
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/items/{item_id}")
def read_item(item_id: int):
    if item_id < 0:
        raise HTTPException(status_code=404, detail="item not found")
    return {"id": item_id}

def write_log(msg: str):
    # 模拟异步写日志
    with open("app.log", "a") as f:
        f.write(msg + "\n")

@app.post("/train")
def train(bg: BackgroundTasks):
    bg.add_task(write_log, "训练任务已启动")
    return {"status": "accepted"}
```

- 中间件在请求/响应两端执行，常用于计时、日志、CORS、限流
- `BackgroundTasks` 适合轻量异步任务（写日志、发通知）；重任务用 Celery / RQ
- `HTTPException` 抛出后由框架转为对应状态码的 JSON 响应

### 1.5 模型服务化实战：用 FastAPI 封装 PyTorch 推理

典型模型服务架构：

```
Client ──HTTP──> uvicorn(gunicorn) ──> FastAPI app
                                          │
                              ┌───────────┴───────────┐
                              │ Depends(get_model)    │
                              │ 全局 model.eval()     │
                              │ torch.no_grad() 推理  │
                              └───────────────────────┘
```

关键模式：
1. **模型单例**：启动时加载到全局变量，避免每次请求重复加载
2. **同步推理**：PyTorch CPU/GPU 推理是阻塞调用，视图用 `def`（自动跑线程池），不要用 `async def` 直接调用
3. **批处理端点**：`POST /batch_predict` 接受 `list[ModelInput]`，内部 `torch.stack` 后一次前向
4. **设备管理**：`model.to(device)`，输入张量也要 `.to(device)`
5. **no_grad**：推理必须 `with torch.no_grad():`，否则会构建计算图导致显存泄漏

---

## 二、核心机制

### 2.1 ASGI 生命周期

ASGI（Asynchronous Server Gateway Interface）是 WSGI 的异步升级版，协议由三方组成：Server（uvicorn/hypercorn）↔ ASGI App（FastAPI/Starlette）↔ 协议事件流。

ASGI 消息流：
```
Client ──HTTP──> Server ──{type:"http.request"}──> App
Client <──HTTP── Server <──{type:"http.response.start"}── App
Client <──HTTP── Server <──{type:"http.response.body"}── App
```

生命周期事件：
- `startup`：应用启动时触发，用于加载模型、初始化连接池
- `shutdown`：应用关闭时触发，用于释放资源
- `http.request` / `http.response.*`：HTTP 请求/响应
- `websocket.connect` / `websocket.receive` / `websocket.send`：WebSocket

### 2.2 Pydantic v2 校验流程

Pydantic v2 把校验核心用 Rust 重写为 `pydantic-core`，流程：

1. **Schema 构建**：模型类定义时生成 JSON Schema（用于 OpenAPI 文档）
2. **Validator 编译**：字段约束编译为 Rust 校验器
3. **运行时校验**：`Model(**data)` → `pydantic-core` 校验 → 返回模型实例或 `ValidationError`
4. **序列化**：`model_dump()` / `model_dump_json()` 高速序列化

v1 → v2 主要差异：
- `parse_obj` → `model_validate`
- `dict()` → `model_dump()`
- `Config` 内部类 → `model_config = ConfigDict(...)`
- `@validator` → `@field_validator` / `@model_validator`

### 2.3 依赖注入解析机制

FastAPI 在应用启动时扫描所有路由的依赖图，构建依赖树。请求到来时：

1. 从根依赖（视图函数参数）开始深度优先遍历
2. 对每个 `Depends(callable)`，先解析其子依赖
3. 调用 callable 得到值，按 `use_cache=True` 缓存（同请求内同依赖只调用一次）
4. 将解析结果注入视图函数

```
predict(inp, model=Depends(get_model))
        │            │
        │            └─ get_model() ── 无子依赖 ── 返回 _model
        └─ Pydantic 校验 inp
```

支持 `yield` 依赖做 teardown：
```python
def get_db():
    db = Session()
    try:
        yield db
    finally:
        db.close()
```

---

## 三、代码实现

完整可运行代码见 [`01-FastAPI使用.py`](./01-FastAPI使用.py)。核心片段：

**Pydantic 请求/响应模型：**
```python
class ModelInput(BaseModel):
    features: list[float] = Field(..., min_length=4, max_length=4)

class ModelOutput(BaseModel):
    prediction: int
    confidence: float
```

**依赖注入加载模型：**
```python
_model_singleton = None

def get_model():
    global _model_singleton
    if _model_singleton is None:
        _model_singleton = MLP(in_dim=4, num_classes=3)
        _model_singleton.eval()
    return _model_singleton
```

**推理端点：**
```python
@app.post("/predict", response_model=ModelOutput)
def predict(inp: ModelInput, model: MLP = Depends(get_model)):
    x = torch.tensor([inp.features], dtype=torch.float32)
    with torch.no_grad():
        logits = model(x)
        prob = torch.softmax(logits, dim=-1)
        conf, pred = prob.max(dim=-1)
    return ModelOutput(prediction=int(pred.item()), confidence=float(conf.item()))
```

**计时中间件：**
```python
@app.middleware("http")
async def timing(request, call_next):
    start = time.perf_counter()
    resp = await call_next(request)
    resp.headers["X-Duration"] = f"{(time.perf_counter()-start)*1000:.1f}ms"
    return resp
```

**代码讲解**：
- `get_model()` 用全局单例避免重复加载，符合生产模式
- `torch.no_grad()` 关闭梯度，节省显存
- `int(pred.item())` 把 0-dim 张量转为 Python 标量，确保 JSON 可序列化
- 中间件 `await call_next(request)` 必须用 `await`，否则响应链断裂

---

## 四、可视化说明

### FastAPI 请求处理流水线

```
┌─────────┐     ┌──────────┐    ┌────────────┐    ┌──────────────┐
│ Client  │ ──> │ uvicorn  │ ─> │ Middleware │ ─> │   Router     │
│ (curl)  │     │ (ASGI)   │    │ (CORS/timer│    │ @app.post    │
└─────────┘     └──────────┘    └────────────┘    └──────┬───────┘
                                                           │
                          ┌────────────────────────────────┤
                          │                                ▼
                  ┌───────────────┐              ┌─────────────────┐
                  │  Pydantic     │ <─────────── │  Depends        │
                  │  校验 ModelInput│             │  get_model()    │
                  └───────┬───────┘              └────────┬────────┘
                          │                                │
                          └──────────┬─────────────────────┘
                                     ▼
                          ┌─────────────────────┐
                          │  视图函数 predict() │
                          │  torch.no_grad()    │
                          │  model(x) 前向推理  │
                          └──────────┬──────────┘
                                     ▼
                          ┌─────────────────────┐
                          │ response_model 校验 │
                          │ → JSON 响应         │
                          └─────────────────────┘
```

### OpenAPI 文档自动生成

启动服务后访问：
- `http://localhost:8000/docs` → Swagger UI（可交互测试）
- `http://localhost:8000/redoc` → ReDoc（只读文档）
- `http://localhost:8000/openapi.json` → 原始 OpenAPI 规范

---

## 五、常见问题与陷阱

1. **同步阻塞调用污染事件循环**：在 `async def` 视图中直接调用 `time.sleep()`、`requests.get()`、同步的 PyTorch 推理，会阻塞整个事件循环，所有请求排队。
   - **解决**：阻塞操作要么改用 `def` 视图（FastAPI 自动放线程池），要么用 `await anyio.to_thread.run_sync(...)`，要么用异步库（`httpx.AsyncClient`、`asyncio.sleep`）。

2. **Pydantic v1 / v2 差异导致代码报错**：v2 移除了 `parse_obj`、`dict()`、`@validator` 等老 API，旧代码迁移会大面积报错。
   - **解决**：用 `model_validate` / `model_dump` / `@field_validator`；必要时 `pip install pydantic[email]` 并启用 v1 兼容模式 `from pydantic.v1 import BaseModel`。

3. **CORS 配置不当**：`allow_origins=["*"]` 配合 `allow_credentials=True` 浏览器会拒绝；前端跨域报错。
   - **解决**：生产环境用白名单 `allow_origins=["https://your.domain"]`，凭证和 `*` 不能同时存在。

4. **生产环境单进程 uvicorn 性能不足**：默认 `uvicorn app:app` 是单 worker，无法利用多核。
   - **解决**：用 `gunicorn -k uvicorn.workers.UvicornWorker -w 4 app:app`，worker 数一般设为 `2*CPU+1`；或直接 `uvicorn app:app --workers 4`。

5. **模型推理显存泄漏**：忘记 `torch.no_grad()` 或 `model.eval()`，请求累积显存直至 OOM。
   - **解决**：推理端点固定模式 `model.eval()` + `with torch.no_grad():`；批处理时显式 `torch.stack` 并控制 batch 上限。

6. **BackgroundTasks 误用做重任务**：在 BackgroundTasks 里跑 10 分钟训练，会阻塞同 worker 后续请求。
   - **解决**：BackgroundTasks 仅用于毫秒级轻任务（写日志、发 webhook）；重任务用 Celery / RQ / Arq 等独立任务队列。

7. **JSON 序列化失败**：直接返回 `torch.Tensor` 或 numpy 数组，FastAPI 无法序列化。
   - **解决**：`.item()` / `.tolist()` 转为 Python 原生类型；或在 `response_model` 中声明 Pydantic 模型让框架转换。

---

## 六、实践练习

完成以下练习巩固所学内容：

1. **🟢 基础接口**（入门）：用 FastAPI 实现 `GET /users/{user_id}` 和 `POST /users` 接口，Pydantic 校验 `user_id: int` 与 `User{name, age, email}` 请求体，访问 `/docs` 验证文档。
2. **🟡 模型推理服务**（进阶）：将一个 2 层 MLP 封装为 `/predict` 与 `/batch_predict` 端点，要求：依赖注入加载模型、`response_model` 限定输出、计时中间件输出 `X-Duration` 头；用 TestClient 写 3 个测试用例。
3. **🔴 异步流式响应**（高级）：实现 `GET /stream` 用 `StreamingResponse` 流式返回 1-100 的数字（每 0.1s 一个），并对比同步实现与异步实现的吞吐差异。
4. **⚫ 生产部署**（专家）：用 gunicorn + uvicorn worker 启动 4 worker，配置 CORS 白名单与日志文件，用 `locust` 或 `wrk` 压测 `/predict` 端点，目标 QPS > 500。

---

## 七、小结

本节核心要点：
- FastAPI = Starlette（ASGI）+ Pydantic（校验），异步原生、类型驱动、自动文档
- 路由参数靠函数注解，请求体靠 Pydantic 模型，依赖复用靠 `Depends`
- **阻塞操作必放线程池**：PyTorch 推理用 `def` 视图，async 视图只做轻 IO
- 模型服务化四件套：全局单例 + `model.eval()` + `torch.no_grad()` + `response_model`
- 生产部署：gunicorn 多 worker + CORS 白名单 + 监控中间件

---

## 八、扩展阅读

- 📖 **官方文档**：[FastAPI 官方教程](https://fastapi.tiangolo.com/zh/tutorial/) - 最完整的中文文档，覆盖所有功能
- 📖 **Pydantic v2 文档**：[pydantic.dev](https://docs.pydantic.dev/2.x/) - v2 迁移指南与性能对比
- 🔗 **Starlette 文档**：[starlette.io](https://www.starlette.io/) - FastAPI 底层 ASGI 框架
- 🔗 **ASGI 规范**：[asgi.readthedocs.io](https://asgi.readthedocs.io/) - 异步网关接口协议
- 🔗 **uvicorn 文档**：[uvicorn.org](https://www.uvicorn.org/) - ASGI server 部署细节
- ➡️ **下一节**：[02-Linux基础知识](./02-Linux基础知识.md)
