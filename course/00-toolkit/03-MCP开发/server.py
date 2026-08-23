import sys
import json
import asyncio
from typing import Optional

from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import (
    PaginatedRequestParams,
    CallToolRequestParams,
    ReadResourceRequestParams,
    GetPromptRequestParams,
    TextContent,
    TextResourceContents,
    PromptMessage,
)
from mcp import (
    ListToolsResult,
    ListResourcesResult,
    ListPromptsResult,
    ReadResourceResult,
    GetPromptResult,
    ToolResultContent,
)

from tools import get_tool_list, call_tool
from resources import get_resource_list, read_resource
from prompts import get_prompt_list, get_prompt


def create_server() -> Server:
    """创建并配置 MCP 服务器。"""
    server = Server("data-tools-server")

    async def handle_list_tools(ctx, params: PaginatedRequestParams) -> ListToolsResult:
        tools = get_tool_list()
        return ListToolsResult(tools=tools)

    async def handle_call_tool(ctx, params: CallToolRequestParams) -> ToolResultContent:
        tool_name = params.name
        arguments = params.arguments or {}
        request_id = ctx.request_id

        result = call_tool(tool_name, arguments)

        is_error = "error" in result
        text_content = json.dumps(result, ensure_ascii=False, indent=2)

        return ToolResultContent(
            tool_use_id=str(request_id),
            content=[{"type": "text", "text": text_content}],
            is_error=is_error,
        )

    async def handle_list_resources(ctx, params: PaginatedRequestParams) -> ListResourcesResult:
        resources = get_resource_list()
        return ListResourcesResult(resources=resources)

    async def handle_read_resource(ctx, params: ReadResourceRequestParams) -> ReadResourceResult:
        uri = params.uri
        result = read_resource(uri)

        if "error" in result:
            return ReadResourceResult(
                contents=[TextResourceContents(
                    uri=uri,
                    text=json.dumps({"error": result["error"]}, ensure_ascii=False),
                    mime_type="application/json",
                )],
                isError=True,
            )

        return ReadResourceResult(
            contents=[TextResourceContents(
                uri=uri,
                text=json.dumps(result.get("content", {}), ensure_ascii=False, indent=2),
                mime_type=result.get("mime_type", "application/json"),
            )],
            isError=False,
        )

    async def handle_list_prompts(ctx, params: PaginatedRequestParams) -> ListPromptsResult:
        prompts = get_prompt_list()
        return ListPromptsResult(prompts=prompts)

    async def handle_get_prompt(ctx, params: GetPromptRequestParams) -> GetPromptResult:
        prompt_name = params.name
        arguments = params.arguments or {}

        result = get_prompt(prompt_name, arguments)

        if "error" in result:
            return GetPromptResult(
                messages=[PromptMessage(
                    role="user",
                    content=TextContent(type="text", text=f"错误: {result['error']}"),
                )],
                description=result.get("error", ""),
            )

        return GetPromptResult(
            messages=[PromptMessage(
                role="user",
                content=TextContent(type="text", text=result.get("content", "")),
            )],
            description=f"提示模板: {prompt_name}",
        )

    server.add_request_handler("tools/list", PaginatedRequestParams, handle_list_tools)
    server.add_request_handler("tools/call", CallToolRequestParams, handle_call_tool)
    server.add_request_handler("resources/list", PaginatedRequestParams, handle_list_resources)
    server.add_request_handler("resources/read", ReadResourceRequestParams, handle_read_resource)
    server.add_request_handler("prompts/list", PaginatedRequestParams, handle_list_prompts)
    server.add_request_handler("prompts/get", GetPromptRequestParams, handle_get_prompt)

    return server


async def run_server():
    """通过 stdio 传输运行 MCP 服务器。"""
    server = create_server()
    print("[MCP 服务器] 正在通过 stdio 启动...", file=sys.stderr)
    async with stdio_server() as (read_stream, write_stream):
        await server.run(
            read_stream,
            write_stream,
            server.create_initialization_options(),
        )


if __name__ == "__main__":
    asyncio.run(run_server())