import os
import json
from typing import Optional


def get_resource_config() -> dict:
    """获取应用配置资源。"""
    config = {
        "app_name": "MCP 演示服务",
        "version": "1.0.0",
        "description": "课程03：MCP开发演示服务器",
        "server_info": {
            "protocol_version": "2024-11-05",
            "capabilities": ["tools", "resources", "prompts"],
        },
        "settings": {
            "max_batch_size": 32,
            "timeout_seconds": 30,
            "log_level": "info",
        },
    }
    return config


def get_resource_dataset_info() -> dict:
    """获取数据集元信息资源。"""
    datasets = {
        "users": {
            "description": "用户数据集",
            "record_count": 4,
            "fields": ["id", "name", "age", "email"],
            "sample_query": "filter:age=>25",
        },
        "products": {
            "description": "商品数据集",
            "record_count": 4,
            "fields": ["id", "name", "price", "stock"],
            "sample_query": "sort:price",
        },
        "orders": {
            "description": "订单数据集",
            "record_count": 3,
            "fields": ["order_id", "user_id", "product_id", "qty", "status"],
            "sample_query": "filter:status=pending",
        },
    }
    return datasets


def get_resource_server_stats() -> dict:
    """获取服务器统计信息。"""
    import time
    return {
        "uptime_seconds": 3600,
        "total_requests": 150,
        "successful_requests": 148,
        "failed_requests": 2,
        "active_connections": 3,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }


RESOURCE_REGISTRY = {
    "app://config": {
        "name": "应用配置",
        "description": "当前 MCP 服务器的应用配置信息",
        "mime_type": "application/json",
        "handler": get_resource_config,
    },
    "dataset://info": {
        "name": "数据集元信息",
        "description": "内置数据集的元信息（字段、记录数等）",
        "mime_type": "application/json",
        "handler": get_resource_dataset_info,
    },
    "server://stats": {
        "name": "服务器统计",
        "description": "服务器运行统计信息",
        "mime_type": "application/json",
        "handler": get_resource_server_stats,
    },
}


def get_resource_list() -> list:
    """获取资源列表。"""
    from mcp.types import Resource
    resources = []
    for uri, info in RESOURCE_REGISTRY.items():
        resources.append(Resource(
            name=info["name"],
            uri=uri,
            description=info["description"],
            mime_type=info["mime_type"],
        ))
    return resources


def read_resource(uri: str) -> dict:
    """读取指定资源。"""
    if uri not in RESOURCE_REGISTRY:
        return {"error": f"资源 '{uri}' 不存在", "available": list(RESOURCE_REGISTRY.keys())}

    info = RESOURCE_REGISTRY[uri]
    handler = info["handler"]
    content = handler()

    return {
        "uri": uri,
        "name": info["name"],
        "mimeType": info["mime_type"],
        "content": content,
    }