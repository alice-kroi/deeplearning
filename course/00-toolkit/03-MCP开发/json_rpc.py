import json
from typing import Any, Optional


def encode_request(method: str, params: Optional[dict] = None, request_id: Optional[int] = None) -> dict:
    """编码 JSON-RPC 2.0 请求。"""
    req = {"jsonrpc": "2.0", "method": method}
    if params is not None:
        req["params"] = params
    if request_id is not None:
        req["id"] = request_id
    return req


def encode_response(result: Any, request_id: int) -> dict:
    """编码 JSON-RPC 2.0 响应。"""
    return {"jsonrpc": "2.0", "id": request_id, "result": result}


def encode_error(error_code: int, error_message: str, request_id: Optional[int] = None) -> dict:
    """编码 JSON-RPC 2.0 错误响应。"""
    err = {"jsonrpc": "2.0", "error": {"code": error_code, "message": error_message}}
    if request_id is not None:
        err["id"] = request_id
    return err


def encode_notification(method: str, params: Optional[dict] = None) -> dict:
    """编码 JSON-RPC 2.0 通知（无id）。"""
    notif = {"jsonrpc": "2.0", "method": method}
    if params is not None:
        notif["params"] = params
    return notif


def decode_message(message_str: str) -> dict:
    """解码 JSON-RPC 2.0 消息。"""
    try:
        msg = json.loads(message_str.strip())
        return msg
    except json.JSONDecodeError as e:
        return encode_error(-32700, f"解析错误: {e}")


def is_request(msg: dict) -> bool:
    """判断是否为请求（有id和method）。"""
    return "method" in msg and "id" in msg


def is_response(msg: dict) -> bool:
    """判断是否为响应（有id和result/error）。"""
    return "id" in msg and ("result" in msg or "error" in msg)


def is_notification(msg: dict) -> bool:
    """判断是否为通知（有method但无id）。"""
    return "method" in msg and "id" not in msg


def validate_message(msg: dict) -> Optional[str]:
    """验证 JSON-RPC 2.0 消息格式，返回错误消息或 None。"""
    if not isinstance(msg, dict):
        return "消息必须是 JSON 对象"
    if msg.get("jsonrpc") != "2.0":
        return "jsonrpc 字段必须为 '2.0'"
    if "method" not in msg and "id" not in msg:
        return "消息必须包含 'method' 或 'id'"
    if "method" in msg:
        if not isinstance(msg["method"], str):
            return "'method' 必须是字符串"
        if "params" in msg and not isinstance(msg["params"], (dict, list)):
            return "'params' 必须是对象或数组"
    if "id" in msg and not isinstance(msg["id"], (str, int, float)):
        return "'id' 必须是字符串或数字"
    if "result" in msg and "error" in msg:
        return "'result' 和 'error' 不能同时存在"
    return None


ERROR_CODES = {
    -32700: "解析错误",
    -32600: "无效请求",
    -32601: "方法不存在",
    -32602: "无效参数",
    -32603: "内部错误",
}


def get_error_message(code: int) -> str:
    """获取错误码对应的描述。"""
    return ERROR_CODES.get(code, f"未知错误码: {code}")