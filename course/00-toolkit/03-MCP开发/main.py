import sys
import os
import json
import asyncio

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from server import create_server, run_server
from client import demo_client, MCPClientWrapper
from json_rpc import encode_request, encode_response, encode_error, encode_notification, decode_message, validate_message


def demo_json_rpc():
    """演示 JSON-RPC 2.0 编解码。"""
    print("=" * 60)
    print("JSON-RPC 2.0 编解码演示")
    print("=" * 60)

    print("\n[1] 编码请求")
    req = encode_request("tools/call", {"name": "calculator", "arguments": {"expression": "1+1"}}, request_id=1)
    print(f"  请求: {json.dumps(req, ensure_ascii=False)}")

    print("\n[2] 编码响应")
    resp = encode_response({"result": 2}, request_id=1)
    print(f"  响应: {json.dumps(resp, ensure_ascii=False)}")

    print("\n[3] 编码错误")
    err = encode_error(-32601, "方法不存在", request_id=2)
    print(f"  错误: {json.dumps(err, ensure_ascii=False)}")

    print("\n[4] 编码通知")
    notif = encode_notification("notifications/initialized")
    print(f"  通知: {json.dumps(notif, ensure_ascii=False)}")

    print("\n[5] 解码并验证消息")
    for msg_str in [json.dumps(req), json.dumps(resp), json.dumps(err), json.dumps(notif)]:
        decoded = decode_message(msg_str)
        validation = validate_message(decoded)
        msg_type = "有效" if validation is None else f"无效: {validation}"
        print(f"  {msg_str[:60]}... -> {msg_type}")

    print("\n[6] 无效消息检测")
    invalid_msgs = [
        '{"jsonrpc": "1.0", "method": "test"}',
        '{"method": "test"}',
        '{"jsonrpc": "2.0", "id": 1, "result": "ok", "error": null}',
    ]
    for msg_str in invalid_msgs:
        decoded = decode_message(msg_str)
        validation = validate_message(decoded)
        if validation:
            print(f"  ✓ 检测到无效: {msg_str[:50]}... -> {validation}")
        else:
            print(f"  ✗ 未检测到: {msg_str[:50]}...")


def demo_server_direct():
    """直接使用服务器对象进行本地方法调用（无需 stdio）。"""
    print("\n" + "=" * 60)
    print("MCP 服务器直接方法调用演示")
    print("=" * 60)

    from tools import get_tool_list, call_tool
    from resources import get_resource_list, read_resource
    from prompts import get_prompt_list, get_prompt

    print("\n[1] 工具列表")
    tools = get_tool_list()
    for tool in tools:
        print(f"  - {tool.name}: {tool.description[:50]}...")

    print("\n[2] 调用计算器")
    result = call_tool("calculator", {"expression": "(15 + 27) * 2"})
    print(f"  (15 + 27) * 2 = {result.get('result', '错误')}")

    print("\n[3] 调用数据查询")
    result = call_tool("data_query", {"dataset": "products", "query": "sort:price"})
    print(f"  商品按价格排序:")
    for item in result.get("results", []):
        print(f"    - {item['name']}: ¥{item['price']}")

    print("\n[4] 资源列表")
    resources = get_resource_list()
    for r in resources:
        print(f"  - {r.uri}: {r.name}")

    print("\n[5] 读取服务器统计")
    result = read_resource("server://stats")
    if "content" in result:
        print(f"  服务器正常运行，已处理 {result['content'].get('total_requests', 0)} 个请求")

    print("\n[6] 提示模板列表")
    prompts = get_prompt_list()
    for p in prompts:
        print(f"  - {p.name}: {p.description}")

    print("\n[7] 获取代码审查提示")
    result = get_prompt("code_review", {"diff_summary": "新增了一个函数", "language": "python"})
    if "content" in result:
        print(f"  提示内容预览: {result['content'][:150]}...")


def main():
    print("=" * 60)
    print("课程03：MCP 开发 - 演示程序")
    print("=" * 60)

    demo_json_rpc()
    demo_server_direct()

    print("\n" + "=" * 60)
    print("提示：完整的 Client-Server 交互需要通过子进程")
    print("运行 'python client.py' 来演示（stdio 传输）")
    print("=" * 60)

    print("\n" + "=" * 60)
    print("所有演示完成！")
    print("=" * 60)
    print("\n核心要点回顾:")
    print("  1. MCP = Client-Server 架构 + JSON-RPC 2.0 协议")
    print("  2. 三大原语: Tools (可调用), Resources (可读取), Prompts (可触发)")
    print("  3. 生命周期: initialize 握手 → 正常操作 → shutdown 关闭")
    print("  4. 传输层: stdio (本地) / HTTP (远程)")
    print("  5. mcp 2.0.0 API: Server + add_request_handler 注册处理器")


if __name__ == "__main__":
    main()