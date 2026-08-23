import math
import re
from typing import Any, Callable


def calculator(expression: str) -> dict:
    """数学表达式计算器，支持基本运算和函数。"""
    allowed_funcs = {
        "sin": math.sin, "cos": math.cos, "tan": math.tan,
        "sqrt": math.sqrt, "log": math.log, "exp": math.exp,
        "abs": abs, "pow": pow, "min": min, "max": max,
        "pi": math.pi, "e": math.e,
    }

    try:
        safe_dict = {"__builtins__": {}}
        safe_dict.update(allowed_funcs)
        result = eval(expression, safe_dict)
        return {"result": float(result), "expression": expression}
    except Exception as e:
        return {"error": str(e), "expression": expression}


def file_reader(path: str) -> dict:
    """文件读取工具（读取小文件内容）。"""
    import os
    try:
        expanded = os.path.expanduser(path)
        if not os.path.exists(expanded):
            return {"error": f"文件不存在: {path}"}
        if os.path.isdir(expanded):
            files = os.listdir(expanded)
            return {"path": path, "type": "directory", "files": files[:20]}
        size = os.path.getsize(expanded)
        if size > 10240:
            return {"error": f"文件过大 ({size} bytes > 10KB)"}
        with open(expanded, "r", encoding="utf-8", errors="replace") as f:
            content = f.read()
        return {"path": path, "type": "file", "content": content, "size": size}
    except Exception as e:
        return {"error": str(e), "path": path}


def data_query(dataset: str, query: str) -> dict:
    """数据查询工具（模拟对数据集的查询）。"""
    datasets = {
        "users": [
            {"id": 1, "name": "张三", "age": 28, "email": "zhangsan@example.com"},
            {"id": 2, "name": "李四", "age": 35, "email": "lisi@example.com"},
            {"id": 3, "name": "王五", "age": 22, "email": "wangwu@example.com"},
            {"id": 4, "name": "赵六", "age": 30, "email": "zhaoliu@example.com"},
        ],
        "products": [
            {"id": 101, "name": "笔记本电脑", "price": 5999, "stock": 50},
            {"id": 102, "name": "无线鼠标", "price": 199, "stock": 200},
            {"id": 103, "name": "机械键盘", "price": 699, "stock": 80},
            {"id": 104, "name": "显示器", "price": 2499, "stock": 30},
        ],
        "orders": [
            {"order_id": "A001", "user_id": 1, "product_id": 101, "qty": 1, "status": "completed"},
            {"order_id": "A002", "user_id": 2, "product_id": 103, "qty": 2, "status": "pending"},
            {"order_id": "A003", "user_id": 3, "product_id": 102, "qty": 3, "status": "shipped"},
        ],
    }

    if dataset not in datasets:
        return {"error": f"数据集 '{dataset}' 不存在", "available": list(datasets.keys())}

    data = datasets[dataset]

    try:
        if query.startswith("filter:"):
            condition = query[len("filter:"):]
            field, _, value = condition.partition("=")
            field = field.strip()
            value = value.strip().strip("'\"")
            filtered = []
            for row in data:
                if field in row and str(row[field]) == value:
                    filtered.append(row)
            return {"dataset": dataset, "query": query, "results": filtered, "count": len(filtered)}
        elif query.startswith("sort:"):
            field = query[len("sort:"):].strip()
            sorted_data = sorted(data, key=lambda r: r.get(field, 0))
            return {"dataset": dataset, "query": query, "results": sorted_data, "count": len(sorted_data)}
        elif query == "all":
            return {"dataset": dataset, "query": query, "results": data, "count": len(data)}
        elif query.startswith("count"):
            return {"dataset": dataset, "query": query, "count": len(data)}
        else:
            return {"dataset": dataset, "query": query, "results": data[:5], "count": len(data), "note": "使用 filter:field=value 或 sort:field 查询"}
    except Exception as e:
        return {"error": str(e), "dataset": dataset, "query": query}


TOOL_REGISTRY = {
    "calculator": {
        "name": "calculator",
        "description": "执行数学表达式计算，支持加减乘除、幂运算、三角函数(sin/cos/tan)、sqrt/sqrt、log/exp/abs/pow等函数以及pi和e常量",
        "input_schema": {
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "数学表达式，如 '2 + 3 * 4' 或 'sin(pi/2) + sqrt(16)'",
                }
            },
            "required": ["expression"],
        },
        "handler": calculator,
    },
    "file_reader": {
        "name": "file_reader",
        "description": "读取本地文件或列出目录内容。支持读取小于10KB的文本文件，或列出目录下的文件列表",
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "文件或目录路径，如 './config.yaml' 或 '/home/user/data'",
                }
            },
            "required": ["path"],
        },
        "handler": file_reader,
    },
    "data_query": {
        "name": "data_query",
        "description": "查询内置数据集（users/products/orders），支持 filter:field=value 过滤、sort:field 排序、count 统计、all 查询全部",
        "input_schema": {
            "type": "object",
            "properties": {
                "dataset": {
                    "type": "string",
                    "description": "数据集名称: users, products, orders",
                },
                "query": {
                    "type": "string",
                    "description": "查询语句，如 'filter:age=>25' 或 'sort:price' 或 'count' 或 'all'",
                },
            },
            "required": ["dataset", "query"],
        },
        "handler": data_query,
    },
}


def get_tool_list() -> list:
    """获取工具列表（MCP 工具格式）。"""
    from mcp.types import Tool
    tools = []
    for name, info in TOOL_REGISTRY.items():
        tools.append(Tool(
            name=info["name"],
            description=info["description"],
            input_schema=info["input_schema"],
        ))
    return tools


def call_tool(name: str, arguments: dict) -> dict:
    """执行指定工具。"""
    if name not in TOOL_REGISTRY:
        return {"error": f"工具 '{name}' 不存在", "available": list(TOOL_REGISTRY.keys())}

    tool_info = TOOL_REGISTRY[name]
    handler = tool_info["handler"]

    try:
        result = handler(**arguments)
        return result
    except TypeError as e:
        return {"error": f"参数错误: {e}"}
    except Exception as e:
        return {"error": f"工具执行错误: {e}"}