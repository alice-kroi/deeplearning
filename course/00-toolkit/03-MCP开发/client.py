import sys
import json
import asyncio
from typing import Optional

from mcp.client import Client
from mcp import ClientSession, StdioServerParameters
from mcp import stdio_client


class MCPClientWrapper:
    """MCP 客户端封装类。"""

    def __init__(self):
        self.client: Optional[Client] = None
        self.session: Optional[ClientSession] = None
        self.session_group: Optional = None

    async def connect_via_stdio(self, server_script: str) -> None:
        """通过 stdio 连接到 MCP 服务器。"""
        server_params = StdioServerParameters(
            command=sys.executable,
            args=[server_script],
        )
        async with stdio_client(server_params) as (read_stream, write_stream):
            self.client = Client(
                name="test-client",
                protocol_version="2024-11-05",
            )
            self.session_group = self.client.session_group()
            self.session = await self.session_group.create_session(
                read_stream, write_stream
            )
            result = await self.session.initialize()
            print(f"[握手] 协议版本: {result.protocolVersion}")
            print(f"[握手] 服务器信息: {result.serverInfo}")
            caps = result.capabilities
            if caps:
                print(f"[握手] 服务器能力: tools={caps.tools is not None}, "
                      f"resources={caps.resources is not None}, "
                      f"prompts={caps.prompts is not None}")

    async def list_tools(self) -> list:
        """获取工具列表。"""
        if not self.session:
            return []
        result = await self.session.list_tools()
        return result.tools

    async def call_tool(self, name: str, arguments: dict) -> dict:
        """调用指定工具。"""
        if not self.session:
            return {"error": "未连接"}
        result = await self.session.call_tool(name, arguments)
        outputs = []
        if result.content:
            for item in result.content:
                if hasattr(item, 'text'):
                    outputs.append(item.text)
        combined_text = "\n".join(outputs) if outputs else str(result)
        try:
            return json.loads(combined_text)
        except json.JSONDecodeError:
            return {"raw_text": combined_text, "is_error": result.isError}

    async def list_resources(self) -> list:
        """获取资源列表。"""
        if not self.session:
            return []
        result = await self.session.list_resources()
        return result.resources

    async def read_resource(self, uri: str) -> dict:
        """读取指定资源。"""
        if not self.session:
            return {"error": "未连接"}
        result = await self.session.read_resource(uri)
        outputs = []
        if result.contents:
            for item in result.contents:
                if hasattr(item, 'text'):
                    try:
                        outputs.append(json.loads(item.text))
                    except json.JSONDecodeError:
                        outputs.append(item.text)
        return {"uri": uri, "contents": outputs, "is_error": result.isError}

    async def list_prompts(self) -> list:
        """获取提示模板列表。"""
        if not self.session:
            return []
        result = await self.session.list_prompts()
        return result.prompts

    async def get_prompt(self, name: str, arguments: dict) -> dict:
        """获取指定提示模板。"""
        if not self.session:
            return {"error": "未连接"}
        result = await self.session.get_prompt(name, arguments)
        messages = []
        if result.messages:
            for msg in result.messages:
                content_text = ""
                if hasattr(msg, 'content') and hasattr(msg.content, 'text'):
                    content_text = msg.content.text
                messages.append({"role": msg.role, "content": content_text})
        return {"name": name, "messages": messages}

    async def disconnect(self) -> None:
        """断开连接。"""
        if self.session:
            await self.session.close()
        if self.session_group:
            await self.session_group.aclose()


async def demo_client():
    """客户端演示：连接服务器并调用工具。"""
    import os
    server_script = os.path.join(os.path.dirname(__file__), "server.py")

    print("=" * 60)
    print("MCP 客户端演示")
    print("=" * 60)

    client = MCPClientWrapper()

    print("\n[1] 连接到 MCP 服务器...")
    try:
        await client.connect_via_stdio(server_script)
    except Exception as e:
        print(f"连接失败: {e}")
        print("提示: 请确保 server.py 可以正常运行")
        return

    print("\n[2] 列出可用工具")
    try:
        tools = await client.list_tools()
        for tool in tools:
            print(f"  工具: {tool.name}")
            print(f"    描述: {tool.description}")
            print(f"    参数: {json.dumps(tool.input_schema, ensure_ascii=False)[:100]}")
    except Exception as e:
        print(f"  获取工具列表失败: {e}")

    print("\n[3] 调用计算器工具")
    try:
        result = await client.call_tool("calculator", {"expression": "2 + 3 * 4"})
        print(f"  表达式: 2 + 3 * 4")
        print(f"  结果: {result}")
    except Exception as e:
        print(f"  调用失败: {e}")

    print("\n[4] 调用文件读取工具")
    try:
        result = await client.call_tool("file_reader", {"path": __file__})
        print(f"  文件路径: {__file__}")
        if "content" in result:
            print(f"  文件内容预览: {result['content'][:200]}...")
        else:
            print(f"  结果: {result}")
    except Exception as e:
        print(f"  调用失败: {e}")

    print("\n[5] 调用数据查询工具")
    try:
        result = await client.call_tool("data_query", {"dataset": "users", "query": "filter:age=28"})
        print(f"  数据集: users, 查询: filter:age=28")
        print(f"  结果: {json.dumps(result, ensure_ascii=False, indent=2)}")
    except Exception as e:
        print(f"  调用失败: {e}")

    print("\n[6] 列出可用资源")
    try:
        resources = await client.list_resources()
        for r in resources:
            print(f"  资源: {r.uri} - {r.name}")
            print(f"    描述: {r.description}")
    except Exception as e:
        print(f"  获取资源列表失败: {e}")

    print("\n[7] 读取配置资源")
    try:
        result = await client.read_resource("app://config")
        print(f"  资源 URI: app://config")
        if result.get("contents"):
            content = result["contents"][0]
            print(f"  内容: {json.dumps(content, ensure_ascii=False, indent=2)[:300]}")
    except Exception as e:
        print(f"  读取资源失败: {e}")

    print("\n[8] 列出可用提示模板")
    try:
        prompts = await client.list_prompts()
        for p in prompts:
            print(f"  模板: {p.name} - {p.description}")
    except Exception as e:
        print(f"  获取提示列表失败: {e}")

    print("\n[9] 获取数据分析提示模板")
    try:
        result = await client.get_prompt("data_analysis", {"dataset": "users", "question": "统计各年龄段用户数量"})
        print(f"  模板: data_analysis")
        if result.get("messages"):
            for msg in result["messages"]:
                print(f"  角色: {msg['role']}")
                print(f"  内容: {msg['content'][:300]}...")
    except Exception as e:
        print(f"  获取提示失败: {e}")

    await client.disconnect()
    print("\n[10] 已断开连接")
    print("\n" + "=" * 60)
    print("MCP 客户端演示完成！")
    print("=" * 60)


if __name__ == "__main__":
    asyncio.run(demo_client())