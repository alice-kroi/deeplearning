"""MCP 开发教学：Model Context Protocol 完整实现演示。

本脚本演示：
1. JSON-RPC 2.0 消息编解码器
2. MCPServer 类：注册 Tools/Resources/Prompts，处理 JSON-RPC 请求
3. MCPClient 类：握手、list、call、read、get 高层 API
4. 完整的 initialize/initialized 握手与能力协商
5. 三个工具：calculator(数学计算)、file_reader(读文件)、data_query(查询数据)
6. 两个资源：配置文件、数据集元信息
7. 一个提示模板：数据分析助手
8. 完整的 Client-Server 交互（打印每条 JSON-RPC 消息）

若 mcp 库可用，额外展示真实 MCP SDK 的用法（不阻塞，仅打印说明）。
若不可用，用纯 Python 实现完整的协议模拟器，确保无依赖也能运行。

运行：python 03-MCP开发.py
依赖：仅标准库（mcp 为可选）
"""

import json
import os
import sys
import time
import uuid
import asyncio
from datetime import datetime
from typing import Any, Callable, Optional

# ============================================================
# 守护第三方导入：mcp 为可选依赖
# ============================================================
try:
    # mcp 库的真实导入（用于展示真实 SDK 用法）
    import mcp  # noqa: F401
    HAS_MCP = True
except ImportError:
    HAS_MCP = False


# ============================================================
# 一、JSON-RPC 2.0 消息编解码器
# ============================================================

# JSON-RPC 标准错误码
JSONRPC_ERRORS = {
    -32700: "Parse error",          # 解析错误
    -32600: "Invalid Request",      # 无效请求
    -32601: "Method not found",     # 方法不存在
    -32602: "Invalid params",       # 无效参数
    -32603: "Internal error",       # 内部错误
}


class JSONRPCError(Exception):
    """JSON-RPC 错误异常。"""

    def __init__(self, code: int, message: str, data: Any = None):
        self.code = code
        self.message = message
        self.data = data
        super().__init__(f"[{code}] {message}")


def encode_request(method: str, params: Any = None,
                   req_id: Optional[int] = None) -> str:
    """编码 JSON-RPC 2.0 请求。

    Args:
        method: 方法名，如 "tools/call"
        params: 参数 dict（命名的）或 list（位置的）
        req_id: 请求 ID，None 时自动生成；通知用 None 但 is_notification=True
    """
    if req_id is None:
        req_id = int(time.time() * 1000) % 100000  # 简单 ID 生成
    msg = {"jsonrpc": "2.0", "id": req_id, "method": method}
    if params is not None:
        msg["params"] = params
    return json.dumps(msg, ensure_ascii=False)


def encode_notification(method: str, params: Any = None) -> str:
    """编码 JSON-RPC 2.0 通知（无 id，无需响应）。"""
    msg = {"jsonrpc": "2.0", "method": method}
    if params is not None:
        msg["params"] = params
    return json.dumps(msg, ensure_ascii=False)


def encode_response(req_id: int, result: Any) -> str:
    """编码 JSON-RPC 2.0 成功响应。"""
    return json.dumps({"jsonrpc": "2.0", "id": req_id, "result": result},
                      ensure_ascii=False)


def encode_error_response(req_id: int, code: int,
                          message: str, data: Any = None) -> str:
    """编码 JSON-RPC 2.0 错误响应。"""
    error = {"code": code, "message": message}
    if data is not None:
        error["data"] = data
    return json.dumps({"jsonrpc": "2.0", "id": req_id, "error": error},
                      ensure_ascii=False)


def decode_message(raw: str) -> dict:
    """解码 JSON-RPC 2.0 消息，返回 dict。

    Raises:
        JSONRPCError: 解析失败或格式非法
    """
    try:
        msg = json.loads(raw)
    except json.JSONDecodeError as e:
        raise JSONRPCError(-32700, f"Parse error: {e}")
    if not isinstance(msg, dict):
        raise JSONRPCError(-32600, "Invalid Request: 不是对象")
    if msg.get("jsonrpc") != "2.0":
        raise JSONRPCError(-32600, "Invalid Request: jsonrpc 版本不是 2.0")
    return msg


def is_request(msg: dict) -> bool:
    """判断是否为请求（有 id 和 method）。"""
    return "id" in msg and "method" in msg


def is_notification(msg: dict) -> bool:
    """判断是否为通知（有 method 无 id）。"""
    return "id" not in msg and "method" in msg


def is_response(msg: dict) -> bool:
    """判断是否为响应（有 id 和 result 或 error）。"""
    return "id" in msg and ("result" in msg or "error" in msg)


# ============================================================
# 二、MCPServer：注册原语 + 处理请求
# ============================================================

class MCPServer:
    """MCP Server 实现：注册 Tools/Resources/Prompts，处理 JSON-RPC 请求。

    这是教学用模拟器，真实场景应使用官方 mcp Python SDK。
    """

    PROTOCOL_VERSION = "2024-11-05"

    def __init__(self, name: str, version: str = "1.0.0"):
        self.name = name
        self.version = version
        self.tools: dict[str, dict] = {}        # name -> tool 定义
        self.resources: dict[str, dict] = {}    # uri -> resource 定义
        self.prompts: dict[str, dict] = {}      # name -> prompt 定义
        self._initialized = False
        self.client_info: dict = {}
        self.client_capabilities: dict = {}

    # --- 注册原语 ---

    def register_tool(self, name: str, description: str,
                      input_schema: dict,
                      handler: Callable[[dict], Any]):
        """注册一个 Tool。"""
        self.tools[name] = {
            "name": name,
            "description": description,
            "inputSchema": input_schema,
            "handler": handler,
        }

    def register_resource(self, uri: str, name: str, description: str,
                          mime_type: str,
                          handler: Callable[[], str]):
        """注册一个 Resource。"""
        self.resources[uri] = {
            "uri": uri,
            "name": name,
            "description": description,
            "mimeType": mime_type,
            "handler": handler,
        }

    def register_prompt(self, name: str, description: str,
                        arguments: list[dict],
                        handler: Callable[[dict], list[dict]]):
        """注册一个 Prompt 模板。"""
        self.prompts[name] = {
            "name": name,
            "description": description,
            "arguments": arguments,
            "handler": handler,
        }

    # --- 能力声明 ---

    def get_capabilities(self) -> dict:
        """返回 Server 支持的能力（用于 initialize 响应）。"""
        return {
            "tools": {"listChanged": False},
            "resources": {"subscribe": False, "listChanged": False},
            "prompts": {"listChanged": False},
        }

    # --- 请求分发 ---

    def handle_request(self, raw_or_dict) -> str:
        """处理一条 JSON-RPC 请求，返回 JSON 响应字符串。

        Args:
            raw_or_dict: JSON 字符串或已解析的 dict
        """
        # 接收消息
        if isinstance(raw_or_dict, str):
            try:
                msg = decode_message(raw_or_dict)
            except JSONRPCError as e:
                return encode_error_response(None, e.code, e.message)
        else:
            msg = raw_or_dict

        # 通知（无 id，无需响应）
        if is_notification(msg):
            self._handle_notification(msg)
            return ""  # 通知无响应

        # 请求
        if not is_request(msg):
            return encode_error_response(msg.get("id"), -32600,
                                         "Invalid Request")

        req_id = msg["id"]
        method = msg["method"]
        params = msg.get("params", {})

        try:
            result = self._dispatch(method, params)
            return encode_response(req_id, result)
        except JSONRPCError as e:
            return encode_error_response(req_id, e.code, e.message)
        except Exception as e:
            return encode_error_response(req_id, -32603,
                                         f"Internal error: {e}")

    def _handle_notification(self, msg: dict):
        """处理通知消息。"""
        method = msg["method"]
        if method == "notifications/initialized":
            self._initialized = True
            # 通知无响应

    def _dispatch(self, method: str, params: dict) -> Any:
        """按 method 路由到对应处理器。"""
        # --- 生命周期 ---
        if method == "initialize":
            return self._handle_initialize(params)

        # 未初始化前只允许 initialize
        if not self._initialized and method != "initialize":
            raise JSONRPCError(-32600, "Server not initialized")

        # --- Tools ---
        if method == "tools/list":
            return self._list_tools()
        elif method == "tools/call":
            return self._call_tool(params)

        # --- Resources ---
        elif method == "resources/list":
            return self._list_resources()
        elif method == "resources/read":
            return self._read_resource(params)

        # --- Prompts ---
        elif method == "prompts/list":
            return self._list_prompts()
        elif method == "prompts/get":
            return self._get_prompt(params)

        # ping
        elif method == "ping":
            return {}

        else:
            raise JSONRPCError(-32601, f"Method not found: {method}")

    # --- 生命周期处理器 ---

    def _handle_initialize(self, params: dict) -> dict:
        """处理 initialize 请求：协商版本、能力、信息。"""
        self.client_info = params.get("clientInfo", {})
        self.client_capabilities = params.get("capabilities", {})
        self._initialized = True  # 简化：收到 initialize 即标记
        return {
            "protocolVersion": self.PROTOCOL_VERSION,
            "capabilities": self.get_capabilities(),
            "serverInfo": {"name": self.name, "version": self.version},
        }

    # --- Tools 处理器 ---

    def _list_tools(self) -> dict:
        """返回工具列表（不含 handler 内部字段）。"""
        tools = []
        for t in self.tools.values():
            tools.append({
                "name": t["name"],
                "description": t["description"],
                "inputSchema": t["inputSchema"],
            })
        return {"tools": tools}

    def _call_tool(self, params: dict) -> dict:
        """执行工具调用。"""
        name = params.get("name")
        arguments = params.get("arguments", {})
        if name not in self.tools:
            raise JSONRPCError(-32602, f"Unknown tool: {name}")
        tool = self.tools[name]
        try:
            result = tool["handler"](arguments)
            # handler 返回字符串或 dict
            if isinstance(result, str):
                content = [{"type": "text", "text": result}]
            elif isinstance(result, dict) and "content" in result:
                content = result["content"]
                return {"content": content,
                        "isError": result.get("isError", False)}
            else:
                content = [{"type": "text", "text": json.dumps(
                    result, ensure_ascii=False)}]
            return {"content": content, "isError": False}
        except Exception as e:
            return {"content": [{"type": "text",
                                 "text": f"工具执行错误: {e}"}],
                    "isError": True}

    # --- Resources 处理器 ---

    def _list_resources(self) -> dict:
        """返回资源列表。"""
        resources = []
        for r in self.resources.values():
            resources.append({
                "uri": r["uri"],
                "name": r["name"],
                "description": r["description"],
                "mimeType": r["mimeType"],
            })
        return {"resources": resources}

    def _read_resource(self, params: dict) -> dict:
        """读取资源内容。"""
        uri = params.get("uri")
        if uri not in self.resources:
            raise JSONRPCError(-32602, f"Unknown resource: {uri}")
        res = self.resources[uri]
        content = res["handler"]()
        return {"contents": [{"uri": uri, "mimeType": res["mimeType"],
                              "text": content}]}

    # --- Prompts 处理器 ---

    def _list_prompts(self) -> dict:
        """返回提示模板列表。"""
        prompts = []
        for p in self.prompts.values():
            prompts.append({
                "name": p["name"],
                "description": p["description"],
                "arguments": p["arguments"],
            })
        return {"prompts": prompts}

    def _get_prompt(self, params: dict) -> dict:
        """渲染提示模板。"""
        name = params.get("name")
        arguments = params.get("arguments", {})
        if name not in self.prompts:
            raise JSONRPCError(-32602, f"Unknown prompt: {name}")
        prompt = self.prompts[name]
        messages = prompt["handler"](arguments)
        return {"messages": messages}


# ============================================================
# 三、MCPClient：封装高层 API
# ============================================================

class MCPClient:
    """MCP Client 实现：封装握手、list、call 等高层 API。

    教学用模拟器：直接持有 Server 引用，模拟消息往返。
    真实场景通过 stdio/HTTP 与远端 Server 通信。
    """

    def __init__(self, server: MCPServer, verbose: bool = True):
        self.server = server
        self.verbose = verbose  # 是否打印每条 JSON-RPC 消息
        self._next_id = 1
        self.server_info: dict = {}
        self.server_capabilities: dict = {}
        self.protocol_version: str = ""
        self._initialized = False

    def _log(self, direction: str, msg: str):
        """打印 JSON-RPC 消息（教学可视化）。"""
        if self.verbose:
            arrow = "──>" if direction == "send" else "<──"
            tag = "Client→Server" if direction == "send" else "Server→Client"
            # 美化打印
            try:
                parsed = json.loads(msg)
                pretty = json.dumps(parsed, ensure_ascii=False, indent=2)
            except Exception:
                pretty = msg
            print(f"\n    [{tag}] {arrow}")
            for line in pretty.split("\n"):
                print(f"      {line}")

    def send_request(self, method: str, params: Any = None) -> dict:
        """发送请求并等待响应，返回 result 或抛出异常。"""
        req_id = self._next_id
        self._next_id += 1
        request_str = encode_request(method, params, req_id)
        self._log("send", request_str)

        # 模拟网络往返：Server 处理
        response_str = self.server.handle_request(request_str)
        self._log("recv", response_str)

        # 解析响应
        if not response_str:
            return {}
        response = decode_message(response_str)
        if "error" in response:
            err = response["error"]
            raise JSONRPCError(err["code"], err["message"], err.get("data"))
        return response.get("result", {})

    def send_notification(self, method: str, params: Any = None):
        """发送通知（无响应）。"""
        notif_str = encode_notification(method, params)
        self._log("send", notif_str)
        # Server 处理通知（无响应）
        self.server.handle_request(notif_str)

    # --- 高层 API ---

    def handshake(self, client_name: str = "demo-client",
                  client_version: str = "1.0.0") -> dict:
        """执行 initialize 握手 + initialized 通知。"""
        print("\n    ════════ MCP 握手阶段 ════════")
        params = {
            "protocolVersion": MCPServer.PROTOCOL_VERSION,
            "capabilities": {"roots": {"listChanged": True}},
            "clientInfo": {"name": client_name, "version": client_version},
        }
        result = self.send_request("initialize", params)
        self.server_info = result.get("serverInfo", {})
        self.server_capabilities = result.get("capabilities", {})
        self.protocol_version = result.get("protocolVersion", "")
        self._initialized = True

        # 发送 initialized 通知
        self.send_notification("notifications/initialized")
        print(f"\n    ✅ 握手完成: {self.server_info.get('name')} "
              f"v{self.server_info.get('version')}, "
              f"协议 {self.protocol_version}")
        return result

    def list_tools(self) -> list[dict]:
        """获取工具列表。"""
        print("\n    ════════ tools/list ════════")
        result = self.send_request("tools/list")
        return result.get("tools", [])

    def call_tool(self, name: str, arguments: dict) -> dict:
        """调用工具。"""
        print(f"\n    ════════ tools/call: {name} ════════")
        params = {"name": name, "arguments": arguments}
        result = self.send_request("tools/call", params)
        return result

    def list_resources(self) -> list[dict]:
        """获取资源列表。"""
        print("\n    ════════ resources/list ════════")
        result = self.send_request("resources/list")
        return result.get("resources", [])

    def read_resource(self, uri: str) -> dict:
        """读取资源。"""
        print(f"\n    ════════ resources/read: {uri} ════════")
        params = {"uri": uri}
        result = self.send_request("resources/read", params)
        return result

    def list_prompts(self) -> list[dict]:
        """获取提示模板列表。"""
        print("\n    ════════ prompts/list ════════")
        result = self.send_request("prompts/list")
        return result.get("prompts", [])

    def get_prompt(self, name: str, arguments: dict) -> dict:
        """渲染提示模板。"""
        print(f"\n    ════════ prompts/get: {name} ════════")
        params = {"name": name, "arguments": arguments}
        result = self.send_request("prompts/get", params)
        return result


# ============================================================
# 四、工具/资源/提示的 handler 实现
# ============================================================

# --- 合成数据集（供 data_query 工具与 dataset 资源使用） ---
SAMPLE_DATASET = [
    {"id": 1, "name": "苹果", "category": "水果", "price": 5.5, "stock": 120},
    {"id": 2, "name": "香蕉", "category": "水果", "price": 3.2, "stock": 200},
    {"id": 3, "name": "牛肉", "category": "肉类", "price": 65.0, "stock": 30},
    {"id": 4, "name": "猪肉", "category": "肉类", "price": 28.0, "stock": 50},
    {"id": 5, "name": "白菜", "category": "蔬菜", "price": 2.0, "stock": 300},
    {"id": 6, "name": "番茄", "category": "蔬菜", "price": 4.5, "stock": 150},
]

SAMPLE_CONFIG = {
    "app_name": "MCP Demo Server",
    "version": "1.0.0",
    "author": "deeplearning course",
    "settings": {
        "max_results": 100,
        "language": "zh-CN",
        "debug": False,
    },
}


def tool_calculator(arguments: dict) -> str:
    """计算器工具：安全执行数学表达式。"""
    expr = arguments.get("expression", "")
    if not expr:
        raise ValueError("expression 参数不能为空")
    # 安全检查：只允许数字、运算符、括号、小数点、空格
    allowed = set("0123456789+-*/().% \t")
    if not all(c in allowed for c in expr):
        raise ValueError(f"表达式含非法字符: {expr}")
    # 安全计算（仅允许算术运算）
    result = eval(expr, {"__builtins__": {}}, {})
    return f"{expr} = {result}"


def tool_file_reader(arguments: dict) -> str:
    """文件读取工具：读取指定文件内容（演示用，限制在当前目录）。"""
    path = arguments.get("path", "")
    if not path:
        raise ValueError("path 参数不能为空")
    # 安全：只允许读取当前目录下的 .txt/.md/.json 文件
    safe_name = os.path.basename(path)
    if not safe_name or "/" in safe_name or "\\" in safe_name:
        raise ValueError("路径不安全，只允许当前目录下的文件名")
    full_path = os.path.join(os.getcwd(), safe_name)
    if not os.path.exists(full_path):
        return f"文件不存在: {safe_name}（这是一个演示工具，请先创建文件）"
    with open(full_path, "r", encoding="utf-8") as f:
        content = f.read(2048)  # 最多读 2KB
    return f"=== {safe_name} (前 2048 字符) ===\n{content}"


def tool_data_query(arguments: dict) -> str:
    """数据查询工具：从合成数据集中按条件查询。"""
    category = arguments.get("category")
    keyword = arguments.get("keyword", "")
    results = SAMPLE_DATASET
    if category:
        results = [r for r in results if r["category"] == category]
    if keyword:
        results = [r for r in results if keyword in r["name"]]
    if not results:
        return f"未找到匹配记录 (category={category}, keyword={keyword})"
    lines = [f"查询到 {len(results)} 条记录："]
    for r in results:
        lines.append(f"  - id={r['id']} {r['name']} [{r['category']}] "
                     f"价格={r['price']} 库存={r['stock']}")
    return "\n".join(lines)


def resource_config_handler() -> str:
    """资源：返回配置文件内容。"""
    return json.dumps(SAMPLE_CONFIG, ensure_ascii=False, indent=2)


def resource_dataset_handler() -> str:
    """资源：返回数据集元信息。"""
    meta = {
        "name": "商品数据集",
        "description": "示例商品库存数据",
        "total_records": len(SAMPLE_DATASET),
        "categories": list(set(r["category"] for r in SAMPLE_DATASET)),
        "schema": {
            "id": "int",
            "name": "string",
            "category": "string",
            "price": "float",
            "stock": "int",
        },
        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    return json.dumps(meta, ensure_ascii=False, indent=2)


def prompt_data_analysis_handler(arguments: dict) -> list[dict]:
    """提示模板：数据分析助手。"""
    dataset = arguments.get("dataset", "未指定")
    question = arguments.get("question", "请分析数据特征并给出建议")
    return [
        {
            "role": "user",
            "content": {
                "type": "text",
                "text": (
                    f"你是一位数据分析专家。\n\n"
                    f"数据集：{dataset}\n"
                    f"分析问题：{question}\n\n"
                    f"请按以下步骤分析：\n"
                    f"1. 概述数据集结构\n"
                    f"2. 识别关键指标与趋势\n"
                    f"3. 给出 3 条可执行建议\n"
                    f"4. 指出潜在风险"
                ),
            },
        }
    ]


# ============================================================
# 五、构建 MCP Server 并注册原语
# ============================================================

def build_demo_server() -> MCPServer:
    """构建教学用 MCP Server，注册 3 个工具 + 2 个资源 + 1 个提示。"""
    server = MCPServer(name="data-tools-server", version="1.0.0")

    # --- 注册 3 个 Tools ---
    server.register_tool(
        name="calculator",
        description="执行数学表达式计算，支持加减乘除、幂运算、括号。"
                    "示例：'2 + 3 * 4' 返回 14，'(10 - 3) / 2' 返回 3.5",
        input_schema={
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "数学表达式，如 '2 + 3 * 4'",
                }
            },
            "required": ["expression"],
        },
        handler=tool_calculator,
    )

    server.register_tool(
        name="file_reader",
        description="读取当前目录下的文本文件内容（.txt/.md/.json），"
                    "最多返回前 2048 字符。参数 path 为文件名。",
        input_schema={
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "文件名（不含路径，仅当前目录）",
                }
            },
            "required": ["path"],
        },
        handler=tool_file_reader,
    )

    server.register_tool(
        name="data_query",
        description="从商品数据集中查询记录。可按 category（水果/肉类/蔬菜）"
                    "或 keyword（商品名关键词）过滤。",
        input_schema={
            "type": "object",
            "properties": {
                "category": {
                    "type": "string",
                    "description": "商品类别：水果、肉类、蔬菜（可选）",
                },
                "keyword": {
                    "type": "string",
                    "description": "商品名关键词（可选）",
                },
            },
            "required": [],
        },
        handler=tool_data_query,
    )

    # --- 注册 2 个 Resources ---
    server.register_resource(
        uri="config://app",
        name="应用配置",
        description="当前应用的 JSON 配置文件",
        mime_type="application/json",
        handler=resource_config_handler,
    )

    server.register_resource(
        uri="dataset://metadata",
        name="数据集元信息",
        description="商品数据集的 schema 与统计信息",
        mime_type="application/json",
        handler=resource_dataset_handler,
    )

    # --- 注册 1 个 Prompt ---
    server.register_prompt(
        name="data_analysis",
        description="数据分析助手：根据数据集与分析问题生成结构化分析提示",
        arguments=[
            {
                "name": "dataset",
                "description": "数据集名称或描述",
                "required": True,
            },
            {
                "name": "question",
                "description": "分析问题（可选，默认分析数据特征）",
                "required": False,
            },
        ],
        handler=prompt_data_analysis_handler,
    )

    return server


# ============================================================
# 六、JSON-RPC 编解码器测试
# ============================================================

def test_jsonrpc_codec():
    """测试 JSON-RPC 2.0 编解码器。"""
    print("  测试 JSON-RPC 2.0 编解码器：\n")

    # 编码请求
    req = encode_request("tools/call",
                         {"name": "calculator", "arguments": {"expression": "2+3"}},
                         req_id=42)
    print(f"    编码请求: {req}")

    # 解码
    msg = decode_message(req)
    assert is_request(msg)
    assert msg["method"] == "tools/call"
    assert msg["id"] == 42
    print(f"    解码成功: method={msg['method']}, id={msg['id']}")

    # 编码通知
    notif = encode_notification("notifications/initialized")
    msg = decode_message(notif)
    assert is_notification(msg)
    assert not is_request(msg)
    print(f"    通知识别: {notif} (is_notification=True)")

    # 编码响应
    resp = encode_response(42, {"content": [{"type": "text", "text": "5"}]})
    msg = decode_message(resp)
    assert is_response(msg)
    print(f"    响应识别: is_response=True")

    # 错误解码
    try:
        decode_message("{invalid json}")
        assert False, "应抛出解析错误"
    except JSONRPCError as e:
        assert e.code == -32700
        print(f"    解析错误捕获: code={e.code}")

    # 错误响应
    err_resp = encode_error_response(42, -32601, "Method not found")
    msg = decode_message(err_resp)
    assert "error" in msg
    print(f"    错误响应: code={msg['error']['code']}, "
          f"message={msg['error']['message']}")

    print("\n    ✅ 所有 JSON-RPC 编解码测试通过")


# ============================================================
# 七、完整 Client-Server 交互演示
# ============================================================

def run_full_interaction():
    """运行完整的 MCP Client-Server 交互演示。"""
    print("  构建教学 MCP Server 并运行完整交互...\n")

    server = build_demo_server()
    client = MCPClient(server, verbose=True)

    # --- 1. 握手 ---
    client.handshake(client_name="demo-client", client_version="1.0.0")

    # --- 2. 列出工具 ---
    tools = client.list_tools()
    print(f"\n    📋 发现 {len(tools)} 个工具：")
    for t in tools:
        print(f"      • {t['name']}: {t['description'][:50]}...")

    # --- 3. 调用工具：calculator ---
    print("\n    " + "=" * 56)
    print("    场景 1：LLM 调用 calculator 工具计算表达式")
    print("=" * 56)
    result = client.call_tool("calculator", {"expression": "2 + 3 * 4"})
    text = result["content"][0]["text"]
    print(f"\n    🔧 工具返回: {text} (isError={result['isError']})")

    # 复杂表达式
    result = client.call_tool("calculator",
                              {"expression": "(100 - 37) / 3 + 2 ** 3"})
    text = result["content"][0]["text"]
    print(f"    🔧 工具返回: {text}")

    # --- 4. 调用工具：data_query ---
    print("\n    " + "=" * 56)
    print("    场景 2：LLM 调用 data_query 查询商品数据")
    print("=" * 56)
    result = client.call_tool("data_query", {"category": "水果"})
    text = result["content"][0]["text"]
    print(f"\n    🔧 工具返回:\n      {text.replace(chr(10), chr(10) + '      ')}")

    result = client.call_tool("data_query", {"keyword": "肉"})
    text = result["content"][0]["text"]
    print(f"\n    🔧 工具返回:\n      {text.replace(chr(10), chr(10) + '      ')}")

    # --- 5. 调用工具：file_reader ---
    print("\n    " + "=" * 56)
    print("    场景 3：LLM 调用 file_reader 读取文件")
    print("=" * 56)
    result = client.call_tool("file_reader", {"path": "nonexistent.txt"})
    text = result["content"][0]["text"]
    print(f"\n    🔧 工具返回: {text}")

    # --- 6. 列出并读取资源 ---
    print("\n    " + "=" * 56)
    print("    场景 4：读取 Resources（只读数据）")
    print("=" * 56)
    resources = client.list_resources()
    print(f"\n    📦 发现 {len(resources)} 个资源：")
    for r in resources:
        print(f"      • {r['uri']}: {r['name']} ({r['mimeType']})")

    result = client.read_resource("config://app")
    content = result["contents"][0]["text"]
    print(f"\n    📄 config://app 内容:\n      "
          f"{content.replace(chr(10), chr(10) + '      ')}")

    result = client.read_resource("dataset://metadata")
    content = result["contents"][0]["text"]
    print(f"\n    📄 dataset://metadata 内容:\n      "
          f"{content.replace(chr(10), chr(10) + '      ')}")

    # --- 7. 获取提示模板 ---
    print("\n    " + "=" * 56)
    print("    场景 5：用户选择 Prompts 模板")
    print("=" * 56)
    prompts = client.list_prompts()
    print(f"\n    💬 发现 {len(prompts)} 个提示模板：")
    for p in prompts:
        print(f"      • {p['name']}: {p['description']}")
        for arg in p["arguments"]:
            req = "必填" if arg.get("required") else "可选"
            print(f"          参数 {arg['name']} ({req}): {arg['description']}")

    result = client.get_prompt(
        "data_analysis",
        {"dataset": "商品数据集（6 条记录，3 个类别）",
         "question": "哪个类别库存最多？价格分布如何？"},
    )
    messages = result["messages"]
    print(f"\n    💬 渲染后提示（{len(messages)} 条消息）：")
    for m in messages:
        text = m["content"]["text"]
        print(f"      [{m['role']}]:")
        print(f"      {text.replace(chr(10), chr(10) + '      ')}")

    # --- 8. 错误处理演示 ---
    print("\n    " + "=" * 56)
    print("    场景 6：错误处理（调用不存在的工具）")
    print("=" * 56)
    try:
        client.call_tool("nonexistent_tool", {})
    except JSONRPCError as e:
        print(f"\n    ❌ 错误捕获: code={e.code}, message={e.message}")

    # --- 9. 能力协商总结 ---
    print("\n    " + "=" * 56)
    print("    能力协商总结")
    print("=" * 56)
    print(f"\n    Server: {client.server_info}")
    print(f"    Server 能力: {json.dumps(client.server_capabilities, ensure_ascii=False)}")
    print(f"    协议版本: {client.protocol_version}")
    print(f"    Client 能力: {json.dumps({'roots': {'listChanged': True}}, ensure_ascii=False)}")


# ============================================================
# 八、真实 MCP SDK 用法说明（若可用）
# ============================================================

def show_real_mcp_sdk_usage():
    """展示真实 MCP SDK 的用法说明（不实际启动，仅打印代码示例）。"""
    print("  真实 MCP Python SDK 用法说明：\n")
    print("  以下是使用官方 mcp 库实现同样 Server 的代码（需 pip install mcp）：\n")

    code = '''# real_mcp_server.py —— 真实 MCP Server（需安装 mcp 库）
import asyncio
from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import Tool, TextContent, Resource, PromptArgument

server = Server("data-tools-server")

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
        result = eval(arguments["expression"], {"__builtins__": {}}, {})
        return [TextContent(type="text", text=str(result))]

@server.list_resources()
async def list_resources() -> list[Resource]:
    return [Resource(uri="config://app", name="配置", mimeType="application/json")]

@server.read_resource()
async def read_resource(uri: str) -> str:
    if uri == "config://app":
        return '{"app_name": "demo"}'

@server.list_prompts()
async def list_prompts() -> list:
    return [...]

async def main():
    async with stdio_server() as (read, write):
        await server.run(read, write, server.create_initialization_options())

if __name__ == "__main__":
    asyncio.run(main())

# 启动方式：在 Claude Desktop 配置文件中声明：
# {
#   "mcpServers": {
#     "data-tools": {"command": "python", "args": ["real_mcp_server.py"]}
#   }
# }
'''
    for line in code.strip().split("\n"):
        print(f"    {line}")

    print("\n  本脚本用纯 Python 模拟器实现相同协议，无需安装 mcp 库即可学习。")


# ============================================================
# 主流程
# ============================================================

def main():
    print("=" * 60)
    print("MCP 开发教学：Model Context Protocol 完整实现演示")
    print("=" * 60)

    # --- 模块 1：环境检测 ---
    print("\n===== 1. 环境检测 =====")
    print(f"  Python 版本：{sys.version.split()[0]}")
    print(f"  mcp 库可用：{HAS_MCP}")
    if HAS_MCP:
        print("  ✅ 检测到 mcp 库，可运行真实 MCP Server")
    else:
        print("  ⚠️  mcp 库未安装，将使用纯 Python 协议模拟器演示")
        print("     安装命令：pip install mcp")
    print("  模拟器完整实现了 JSON-RPC 2.0 + MCP 生命周期，无需依赖")

    # --- 模块 2：JSON-RPC 编解码测试 ---
    print("\n===== 2. JSON-RPC 2.0 编解码器测试 =====")
    test_jsonrpc_codec()

    # --- 模块 3：构建 Server ---
    print("\n===== 3. 构建 MCP Server 并注册原语 =====")
    server = build_demo_server()
    print(f"  Server: {server.name} v{server.version}")
    print(f"  协议版本: {server.PROTOCOL_VERSION}")
    print(f"  已注册 Tools ({len(server.tools)}): "
          f"{', '.join(server.tools.keys())}")
    print(f"  已注册 Resources ({len(server.resources)}): "
          f"{', '.join(r['name'] for r in server.resources.values())}")
    print(f"  已注册 Prompts ({len(server.prompts)}): "
          f"{', '.join(server.prompts.keys())}")

    # --- 模块 4：完整 Client-Server 交互 ---
    print("\n===== 4. 完整 Client-Server 交互演示 =====")
    print("  （下方打印每条 JSON-RPC 消息，展示协议细节）")
    run_full_interaction()

    # --- 模块 5：真实 SDK 用法说明 ---
    print("\n===== 5. 真实 MCP SDK 用法说明 =====")
    show_real_mcp_sdk_usage()

    # --- 模块 6：协议对比 ---
    print("\n===== 6. MCP vs OpenAI Function Calling 对比 =====")
    comparison = [
        ("定位",     "单次 API 调用",        "持久会话协议"),
        ("协议",     "OpenAI 私有",          "开放 JSON-RPC 2.0"),
        ("工具发现", "静态（硬编码）",        "动态（tools/list）"),
        ("传输",     "HTTPS",               "stdio / HTTP / SSE"),
        ("状态",     "无状态",               "有状态（会话保持）"),
        ("能力协商", "无",                   "initialize 阶段协商"),
        ("Resources","不支持",              "✅ 支持"),
        ("Prompts",  "不支持",              "✅ 支持"),
        ("跨平台",   "仅 OpenAI",           "Anthropic/Google/IDE"),
        ("适用场景", "单次工具调用",         "IDE/Agent 持久接入"),
    ]
    print(f"  {'维度':<12}{'OpenAI FC':<22}{'MCP':<22}")
    print(f"  {'-'*12}{'-'*22}{'-'*22}")
    for dim, fc, mcp in comparison:
        print(f"  {dim:<12}{fc:<22}{mcp:<22}")

    # --- 模块 7：常见陷阱 ---
    print("\n===== 7. 常见陷阱 =====")
    print("  ⚠️  stdio 传输：Server 不能用 print 输出到 stdout（会破坏协议）")
    print("      → 日志用 print(..., file=sys.stderr) 或 logging")
    print("  ⚠️  异步阻塞：Tool handler 不能调用 time.sleep / requests")
    print("      → 用 asyncio.sleep / httpx.AsyncClient / asyncio.to_thread")
    print("  ⚠️  工具描述质量差：LLM 不知何时调用、参数怎么传")
    print("      → description 详细，inputSchema 每字段加 description")
    print("  ⚠️  能力协商：不假设对端支持某特性")
    print("      → 检查 initialize 阶段声明的 capabilities")
    print("  ⚠️  错误处理：Tool 异常未捕获会导致 Server 内部错误")
    print("      → handler 用 try/except，返回 isError=true + 友好文本")

    # --- 模块 8：生命周期总结 ---
    print("\n===== 8. MCP 生命周期总结 =====")
    print("  1. initialize (Client→Server): 协商版本+能力")
    print("  2. initialize response (Server→Client): 返回能力声明")
    print("  3. notifications/initialized (Client→Server): 握手完成通知")
    print("  4. 正常操作: tools/list, tools/call, resources/*, prompts/*")
    print("  5. shutdown / 传输层关闭: 结束会话")

    print("\n" + "=" * 60)
    print("教学示例运行完成 ✅")
    print("=" * 60)


if __name__ == "__main__":
    main()
