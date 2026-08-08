---
title: "MCP 开发"
module: "toolkit"
stage: "toolkit"
difficulty: "进阶-高级"
duration: "4小时"
prerequisites: ["Python 异步基础", "JSON 与 JSON-RPC 概念", "了解 LLM Function Calling"]
learning_objectives:
  - "理解 MCP（Model Context Protocol）的架构、三大原语（Tools/Resources/Prompts）与 JSON-RPC 2.0 传输"
  - "掌握 MCP 生命周期：initialize 握手、能力协商、工具调用、资源读取、提示获取"
  - "能用 Python MCP SDK 或纯协议实现编写 MCP Server，对比 MCP 与 OpenAI Function Calling 的差异"
status: "未开始"
created_at: "2026-08-08"
---

# MCP 开发

> 难度：进阶-高级 | 时长：4小时 | 状态：未开始

## 学习目标

完成本课程后，你将能够：
1. 解释 MCP 解决的"工具接入碎片化"问题，画出 Client-Server 架构与消息流
2. 用 Python 实现 MCP Server，定义 Tools/Resources/Prompts 三类原语
3. 对比 MCP 与 OpenAI Function Calling，理解能力协商与生命周期管理，规避 stdio 阻塞等陷阱

## 前置知识

- Python `async`/`await` 异步编程基础
- JSON 数据格式与 JSON-RPC 2.0 规范
- 了解大模型 Function Calling / Tool Use 机制
- 命令行与标准输入输出（stdio）概念

---

## 一、概念讲解

**MCP（Model Context Protocol，模型上下文协议）** 是 Anthropic 于 2024 年 11 月开源的开放协议，旨在标准化 LLM 应用与外部工具/数据源之间的连接。它的核心动机是解决**工具接入碎片化**：每个 LLM 平台（OpenAI、Anthropic、Google）都有自己的 Function Calling 格式，每个 IDE（Cursor、Windsurf、Claude Desktop）都要为每个工具写适配层，导致 M×N 的集成矩阵爆炸。

MCP 通过定义一套统一的协议，把问题降为 M+N：工具提供方只需实现一次 MCP Server，任何支持 MCP 的 Client（IDE/Agent）都能调用。

### 1.1 MCP 架构：Client - Server - 三大原语

MCP 采用客户端-服务端架构：

```
┌─────────────────┐         ┌─────────────────┐         ┌─────────────────┐
│  MCP Host       │         │  MCP Client     │         │  MCP Server     │
│  (Claude Desktop│ <─────> │  (协议适配层)    │ <─────> │  (工具提供方)    │
│   / Cursor IDE) │  JSON-  │                 │  JSON-  │                 │
│                 │  RPC    │                 │  RPC    │                 │
└─────────────────┘         └─────────────────┘         └─────────────────┘
       │                                                      │
       │ 用户交互                                              │ 实现
       ▼                                                      ▼
   ┌─────────┐                                      ┌──────────────────┐
   │   LLM   │                                      │ Tools/Resources/ │
   │ (Claude)│                                      │ Prompts          │
   └─────────┘                                      └──────────────────┘
```

**三大原语（Primitives）**：

| 原语 | 方向 | 用途 | 类比 |
|------|------|------|------|
| **Tools** | LLM → Server | 模型主动调用的函数（带副作用） | POST API / Function Calling |
| **Resources** | Server → LLM | 暴露给模型读取的数据（无副作用） | GET API / 文件 |
| **Prompts** | User → Server | 预定义提示模板（用户选择触发） | 斜杠命令 / 快捷指令 |

**传输层（Transport）**：
- **stdio**：本地进程通信，Client 启动 Server 子进程，通过 stdin/stdout 交换 JSON-RPC 消息。适合 IDE 集成本地工具。
- **Streamable HTTP**（原 SSE）：远程通信，Server 作为 HTTP 服务，Client 通过 HTTP POST/SSE 连接。适合远程工具服务。

### 1.2 JSON-RPC 2.0 传输

MCP 消息格式基于 JSON-RPC 2.0，每条消息是一个 JSON 对象：

**请求（Request）**：
```json
{
  "jsonrpc": "2.0",
  "id": 1,
  "method": "tools/call",
  "params": {
    "name": "calculator",
    "arguments": {"expression": "2 + 3 * 4"}
  }
}
```

**响应（Response）**：
```json
{
  "jsonrpc": "2.0",
  "id": 1,
  "result": {
    "content": [{"type": "text", "text": "14"}],
    "isError": false
  }
}
```

**通知（Notification，无 id，无需响应）**：
```json
{
  "jsonrpc": "2.0",
  "method": "notifications/initialized"
}
```

**错误（Error）**：
```json
{
  "jsonrpc": "2.0",
  "id": 1,
  "error": {"code": -32601, "message": "Method not found"}
}
```

标准错误码：`-32700` 解析错误、`-32600` 无效请求、`-32601` 方法不存在、`-32602` 无效参数、`-32603` 内部错误。

### 1.3 Tools：工具定义与执行

Tools 是 MCP 最常用的原语，让 LLM 能执行操作（查询数据库、调 API、运行代码）。每个 Tool 有 JSON Schema 描述：

```python
{
    "name": "calculator",
    "description": "执行数学表达式计算，支持加减乘除、幂运算、函数调用",
    "inputSchema": {
        "type": "object",
        "properties": {
            "expression": {
                "type": "string",
                "description": "数学表达式，如 '2 + 3 * 4'"
            }
        },
        "required": ["expression"]
    }
}
```

调用流程：
1. Client 调用 `tools/list` → Server 返回工具列表
2. LLM 根据用户意图选择工具，Client 调用 `tools/call` 并传入 `name` + `arguments`
3. Server 执行工具，返回 `content`（text/image/resource）+ `isError` 标志

**与 OpenAI Function Calling 对比**：

| 维度 | OpenAI Function Calling | MCP Tools |
|------|------------------------|-----------|
| 协议 | 厂商私有（OpenAI API 格式） | 开放标准（JSON-RPC 2.0） |
| 工具发现 | 静态：请求时硬编码 tools 列表 | 动态：`tools/list` 运行时发现 |
| 传输 | HTTP API 调用 | stdio / HTTP / SSE |
| 状态 | 无状态，每次请求带全部 tools | 有状态，Server 维护会话 |
| 生态 | 仅 OpenAI | 跨平台（Anthropic/Google/IDE） |
| 错误处理 | HTTP 状态码 | JSON-RPC error + isError 字段 |

### 1.4 Resources：资源读取与订阅

Resources 暴露只读数据给 LLM，用 URI 标识：

```python
{
    "uri": "file:///data/config.yaml",
    "name": "应用配置文件",
    "description": "当前应用的 YAML 配置",
    "mimeType": "text/yaml"
}
```

- Client 调用 `resources/list` 获取资源列表
- Client 调用 `resources/read` + `uri` 读取内容
- 支持 `resources/subscribe` 订阅变更（Server 通过 `notifications/resources/updated` 推送）

典型资源：文件系统文件、数据库表、API 响应、日志文件、配置信息。

### 1.5 Prompts：提示模板

Prompts 是预定义的提示模板，用户可从 IDE 菜单选择触发：

```python
{
    "name": "data_analysis",
    "description": "数据分析助手：根据数据集生成分析建议",
    "arguments": [
        {
            "name": "dataset",
            "description": "数据集名称",
            "required": true
        },
        {
            "name": "question",
            "description": "分析问题",
            "required": false
        }
    ]
}
```

- Client 调用 `prompts/list` 获取模板列表
- Client 调用 `prompts/get` + `name` + `arguments` 渲染最终提示
- 返回 `messages` 列表（role + content），直接喂给 LLM

### 1.6 传输层详解

**stdio 传输**（本地，最常用）：
- Client 启动 Server 作为子进程
- Client 通过子进程的 stdin 发送 JSON-RPC 请求
- Server 通过 stdout 返回响应
- stderr 用于日志（不参与协议）
- 每条消息以换行符分隔（newline-delimited JSON）
- **关键约束**：Server 不能往 stdout 打印任何非协议内容，否则会破坏消息解析

**Streamable HTTP 传输**（远程）：
- Server 作为 HTTP 服务监听某端口
- Client 通过 `POST /mcp` 发送请求
- Server 通过 SSE（Server-Sent Events）流式返回
- 支持多 Client 连接，需会话管理

### 1.7 开发实战：用 Python MCP SDK 写 Server

```python
from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import Tool, TextContent
import asyncio

server = Server("my-tools")

@server.list_tools()
async def list_tools() -> list[Tool]:
    return [
        Tool(
            name="calculator",
            description="执行数学表达式计算",
            inputSchema={
                "type": "object",
                "properties": {"expression": {"type": "string"}},
                "required": ["expression"],
            },
        )
    ]

@server.call_tool()
async def call_tool(name: str, arguments: dict) -> list[TextContent]:
    if name == "calculator":
        result = eval(arguments["expression"])  # 实际应安全解析
        return [TextContent(type="text", text=str(result))]

async def main():
    async with stdio_server() as (read, write):
        await server.run(read, write, server.create_initialization_options())

if __name__ == "__main__":
    asyncio.run(main())
```

启动方式：在 Claude Desktop 的配置文件中声明 Server 命令，Client 会自动启动子进程。

---

## 二、核心机制

### 2.1 MCP 生命周期与消息流

MCP 连接遵循严格的生命周期：

```
Client                                    Server
  │                                         │
  │  1. initialize (protocolVersion,        │
  │     capabilities, clientInfo)           │
  │ ──────────────────────────────────────> │
  │                                         │
  │  2. initialize response                 │
  │     (protocolVersion, capabilities,     │
  │      serverInfo)                        │
  │ <────────────────────────────────────── │
  │                                         │
  │  3. notifications/initialized           │
  │ ──────────────────────────────────────> │  (通知，无响应)
  │                                         │
  │  ═══════════ 正常操作阶段 ═══════════   │
  │                                         │
  │  4. tools/list                          │
  │ ──────────────────────────────────────> │
  │ <────────────────────────────────────── │  返回工具列表
  │                                         │
  │  5. tools/call (name, arguments)        │
  │ ──────────────────────────────────────> │
  │ <────────────────────────────────────── │  返回执行结果
  │                                         │
  │  6. resources/list, resources/read      │
  │ ──────────────────────────────────────> │
  │ <────────────────────────────────────── │
  │                                         │
  │  7. prompts/list, prompts/get           │
  │ ──────────────────────────────────────> │
  │ <────────────────────────────────────── │
  │                                         │
  │  ═══════════ 关闭阶段 ═══════════════   │
  │                                         │
  │  8. shutdown (或传输层关闭)              │
  │ ──────────────────────────────────────> │
  │                                         │
```

**三个阶段**：
1. **初始化**：Client 发 `initialize`，协商协议版本与能力，Server 返回自己的能力声明；Client 收到后发 `notifications/initialized` 通知
2. **正常操作**：Client 按需调用 `tools/*`、`resources/*`、`prompts/*` 方法
3. **关闭**：stdio 传输关闭 stdin 即触发关闭；HTTP 传输显式发 `shutdown`

### 2.2 能力协商（Capabilities）

`initialize` 阶段双方声明各自支持的能力，避免调用不存在的特性：

```json
// Client 声明
{
  "capabilities": {
    "roots": {"listChanged": true},
    "sampling": {}
  }
}

// Server 声明
{
  "capabilities": {
    "tools": {"listChanged": true},
    "resources": {"subscribe": true, "listChanged": true},
    "prompts": {"listChanged": true}
  }
}
```

- Client 能力：`roots`（暴露文件系统根给 Server）、`sampling`（让 Server 请求 Client 调用 LLM）
- Server 能力：`tools`/`resources`/`prompts`（声明提供哪些原语）+ `listChanged`（是否支持动态变更通知）+ `subscribe`（资源订阅）

### 2.3 MCP vs OpenAI Function Calling 对比表

| 维度 | OpenAI Function Calling | MCP |
|------|------------------------|-----|
| **定位** | 单次 API 调用的工具描述 | 持久会话的工具协议 |
| **协议** | OpenAI 私有 API | 开放 JSON-RPC 2.0 标准 |
| **工具发现** | 静态：每次请求硬编码 tools | 动态：`tools/list` 运行时发现 |
| **传输** | HTTPS | stdio / HTTP / SSE |
| **状态** | 无状态 | 有状态（初始化后保持会话） |
| **能力协商** | 无 | initialize 阶段协商 |
| **资源** | 不支持（只有 tools） | Resources 原语 |
| **提示模板** | 不支持 | Prompts 原语 |
| **跨平台** | 仅 OpenAI | Anthropic/Google/IDE 通用 |
| **生态** | OpenAI 生态 | M+N 集成矩阵（开放） |
| **错误处理** | HTTP 状态码 + JSON | JSON-RPC error + isError |
| **适用场景** | 单次工具调用 | IDE/Agent 持久工具接入 |

**何时用 MCP**：构建 IDE 插件、Agent 框架、需要跨 LLM 平台复用工具、需要资源/提示模板能力。
**何时用 Function Calling**：单一 OpenAI 应用、简单工具调用、无需持久会话。

---

## 三、代码实现

完整可运行代码见 [`03-MCP开发.py`](./03-MCP开发.py)。由于 `mcp` 库通常未安装，脚本实现了完整的**纯 Python MCP 协议模拟器**，演示 Client-Server 完整交互。

核心片段：

**MCPServer 类（注册原语）：**
```python
class MCPServer:
    def __init__(self, name, version="1.0.0"):
        self.name = name
        self.version = version
        self.tools = {}       # name -> {description, inputSchema, handler}
        self.resources = {}   # uri -> {name, description, mimeType, handler}
        self.prompts = {}     # name -> {description, arguments, handler}

    def register_tool(self, name, description, input_schema, handler):
        self.tools[name] = {"description": description,
                            "inputSchema": input_schema, "handler": handler}
```

**JSON-RPC 请求分发：**
```python
def handle_request(self, request):
    method = request["method"]
    if method == "initialize":
        return self._initialize(request)
    elif method == "tools/list":
        return self._list_tools(request)
    elif method == "tools/call":
        return self._call_tool(request)
    # ... resources/*, prompts/*
```

**完整 Client-Server 交互：**
```python
server = MCPServer("data-tools")
server.register_tool("calculator", "数学计算", {...}, calc_handler)
client = MCPClient(server)
client.handshake()           # initialize + initialized
client.list_tools()          # tools/list
client.call_tool("calculator", {"expression": "2+3*4"})  # tools/call
```

**代码讲解**：
- 模拟器用纯 Python 实现 JSON-RPC 2.0 编解码，每条消息打印为 JSON
- `MCPServer.handle_request` 是核心分发器，按 method 路由到各原语处理器
- `MCPClient` 封装握手、list、call 等高层 API，内部调用 `send_request`
- 即使无 `mcp` 库，也能完整理解协议消息流

---

## 四、可视化说明

### MCP 三大原语协作关系

```
                        ┌──────────────────────────────┐
                        │          MCP Client          │
                        │   (IDE / Agent / LLM 桥)     │
                        └──────────────┬───────────────┘
                                       │ JSON-RPC 2.0
            ┌──────────────────────────┼──────────────────────────┐
            │                          │                          │
            ▼                          ▼                          ▼
   ┌─────────────────┐      ┌─────────────────┐      ┌─────────────────┐
   │   Tools         │      │   Resources     │      │   Prompts       │
   │   (LLM 调用)    │      │   (LLM 读取)    │      │   (用户选择)    │
   │                 │      │                 │      │                 │
   │  tools/list     │      │  resources/list │      │  prompts/list   │
   │  tools/call ──> │      │  resources/read │      │  prompts/get ──>│
   │  返回执行结果   │      │  返回数据内容   │      │  返回渲染后消息 │
   └─────────────────┘      └─────────────────┘      └─────────────────┘
            │                          │                          │
            ▼                          ▼                          ▼
   ┌─────────────────┐      ┌─────────────────┐      ┌─────────────────┐
   │ calculator      │      │ file:///config  │      │ data_analysis   │
   │ file_reader     │      │ dataset://info  │      │ code_review     │
   │ data_query      │      │ db://users      │      │ debug_helper    │
   └─────────────────┘      └─────────────────┘      └─────────────────┘
```

### 工具调用时序

```
用户: "帮我计算 2+3*4，并读取配置文件"
  │
  ▼
LLM 分析意图 ──> 需要工具: calculator, file_reader
  │
  ▼
Client: tools/list ──────────> Server
Client <────────── 返回 [calculator, file_reader, ...]
  │
  ▼
Client: tools/call calculator {expr:"2+3*4"} ──> Server
Client <────────── 返回 [{type:text, text:"14"}]
  │
  ▼
Client: tools/call file_reader {path:"config"} ──> Server
Client <────────── 返回 [{type:text, text:"...配置内容..."}]
  │
  ▼
LLM 综合工具结果 ──> 生成最终回答给用户
```

---

## 五、常见问题与陷阱

1. **stdio 传输被 print 污染**：Server 用 `print()` 调试输出到 stdout，会破坏 JSON-RPC 消息解析，Client 报解析错误。
   - **解决**：所有日志输出到 stderr（`print(..., file=sys.stderr)`）；用 `logging` 模块配置 stderr handler；切勿用 stdout 打印任何非协议内容。

2. **同步阻塞污染异步事件循环**：MCP SDK 是异步的，在 Tool handler 里调用 `requests.get()`、`time.sleep()`、同步文件 IO 会阻塞整个 Server。
   - **解决**：用 `httpx.AsyncClient`、`asyncio.sleep`、`aiofiles`；阻塞操作用 `await asyncio.to_thread(...)` 放线程池。

3. **工具描述质量差导致 LLM 误调用**：`description` 写得太简略（如"计算器"），LLM 不知道何时该用、参数怎么传，导致乱调用或不调用。
   - **解决**：description 详细说明用途、适用场景、参数含义；`inputSchema` 的每个字段都加 `description`；用 few-shot 示例展示典型调用。

4. **能力协商不一致**：Server 声明了 `resources.subscribe` 但 Client 未声明支持，Server 发订阅通知时 Client 忽略或报错。
   - **解决**：调用前检查双方 `initialize` 阶段声明的 capabilities；不假设对端支持某特性；用 `listChanged`/`subscribe` 等标志位门控。

5. **协议版本不匹配**：Client 用 `2024-11-05` 版本，Server 用 `2025-03-26` 版本，新增方法无法识别。
   - **解决**：`initialize` 阶段协商共同支持的协议版本；Client 降级到 Server 支持的版本；关注 MCP 规范更新日志。

6. **错误处理不当**：Tool 执行抛异常未捕获，Server 返回内部错误，LLM 无法理解失败原因。
   - **解决**：Tool handler 用 try/except 捕获所有异常，返回 `isError: true` + 友好错误文本；不要让异常冒泡到协议层。

7. **资源 URI 冲突**：多个 Server 注册相同 URI scheme（如 `file://`），Client 路由混乱。
   - **解决**：用自定义 scheme（如 `myapp://`、`db://`）；URI 包含 Server 标识前缀；Client 维护 Server→URI 映射。

8. **HTTP 传输会话丢失**：Streamable HTTP 模式下，Server 重启后会话状态丢失，Client 未重连导致后续调用失败。
   - **解决**：Server 用 session ID 持久化关键状态；Client 实现重连与重新 initialize 逻辑；关键操作设计为幂等。

---

## 六、实践练习

完成以下练习巩固所学内容：

1. **🟢 协议理解**（入门）：用本课的 MCP 模拟器，手动构造一条 `tools/call` JSON-RPC 请求（不使用 MCPClient 封装），调用 `calculator` 工具计算 `(15 + 27) * 2`，并解析响应。
2. **🟡 自定义 MCP Server**（进阶）：用纯 Python 扩展模拟器，新增 2 个工具：① `unit_convert`（单位换算，如厘米转英寸）② `text_stats`（统计文本字数、行数、词频 top3）；新增 1 个 Resource `stats://server` 返回服务器统计信息；用 MCPClient 完整测试。
3. **🔴 真实 MCP SDK**（高级）：安装 `mcp` 库，用 `@server.list_tools()` 和 `@server.call_tool()` 装饰器实现一个真实的 stdio MCP Server（含 3 个工具），在 Claude Desktop 或 Cursor 中配置并验证可调用。
4. **⚫ 协议对比**（专家）：实现同一个"数据库查询"功能的两版本：① OpenAI Function Calling 格式 ② MCP Tools 格式；对比工具发现、调用、错误处理的差异；写一份迁移文档说明从 Function Calling 迁移到 MCP 的步骤。

---

## 七、小结

本节核心要点：
- MCP 解决工具接入碎片化，把 M×N 集成降为 M+N，基于 JSON-RPC 2.0 开放标准
- 三大原语：Tools（LLM 调用）、Resources（LLM 读取）、Prompts（用户触发）
- 生命周期三阶段：initialize 握手 → 正常操作 → shutdown 关闭；能力协商决定可用特性
- 传输层：stdio（本地，禁止 stdout 污染）、Streamable HTTP（远程）
- 与 Function Calling 核心差异：开放协议、动态发现、有状态会话、多原语支持

---

## 八、扩展阅读

- 📄 **规范文档**：[Model Context Protocol Specification](https://modelcontextprotocol.io/specification) - 官方协议规范
- 📖 **官方文档**：[modelcontextprotocol.io](https://modelcontextprotocol.io/) - MCP 官方文档与教程
- 🔗 **Python SDK**：[github.com/modelcontextprotocol/python-sdk](https://github.com/modelcontextprotocol/python-sdk) - 官方 Python SDK
- 🔗 **TypeScript SDK**：[github.com/modelcontextprotocol/typescript-sdk](https://github.com/modelcontextprotocol/typescript-sdk) - 官方 TS SDK
- 🔗 **JSON-RPC 2.0 规范**：[jsonrpc.org/specification](https://www.jsonrpc.org/specification) - 底层传输协议
- 🔗 **Anthropic 博客**：[Introducing MCP](https://www.anthropic.com/news/model-context-protocol) - MCP 发布公告
- 🔗 **Awesome MCP Servers**：[github.com/punkpeye/awesome-mcp-servers](https://github.com/punkpeye/awesome-mcp-servers) - 社区 Server 集合
- ➡️ **下一节**：[04-Skill开发](./04-Skill开发.md)
