from typing import Optional


def prompt_data_analysis(dataset: str = "", question: str = "") -> str:
    """数据分析助手提示模板。"""
    return f"""你是一位数据分析助手。请根据以下信息进行分析：

数据集: {dataset}
分析问题: {question}

请按以下步骤分析：
1. 理解数据集结构和关键字段
2. 根据问题选择合适的查询方法（filter/sort/count）
3. 执行查询并解读结果
4. 给出数据洞察和建议

请用中文回答。"""


def prompt_code_review(diff_summary: str = "", language: str = "python") -> str:
    """代码审查提示模板。"""
    return f"""你是一位代码审查专家。请审查以下代码变更：

语言: {language}
变更摘要: {diff_summary}

请从以下维度进行审查：
1. **正确性**: 代码逻辑是否正确，边界条件是否处理
2. **安全性**: 是否存在安全漏洞（SQL注入、XSS等）
3. **可读性**: 命名是否清晰，代码结构是否清晰
4. **性能**: 是否存在性能问题
5. **最佳实践**: 是否符合业界最佳实践

请用中文给出结构化审查意见。"""


def prompt_debug_helper(error_message: str = "", context: str = "") -> str:
    """调试助手提示模板。"""
    return f"""你是一位调试助手。请帮助分析和解决以下问题：

错误信息: {error_message}
上下文: {context}

请按以下步骤帮助调试：
1. 分析错误信息的含义和可能原因
2. 提出2-3个最可能的根因
3. 建议排查步骤和诊断方法
4. 提供修复方案

请用中文回答。"""


PROMPT_REGISTRY = {
    "data_analysis": {
        "name": "data_analysis",
        "description": "数据分析助手：根据数据集生成分析建议",
        "arguments": [
            {"name": "dataset", "description": "数据集名称", "required": True},
            {"name": "question", "description": "分析问题", "required": False},
        ],
        "handler": prompt_data_analysis,
    },
    "code_review": {
        "name": "code_review",
        "description": "代码审查助手：审查代码变更并给出结构化反馈",
        "arguments": [
            {"name": "diff_summary", "description": "代码变更摘要", "required": True},
            {"name": "language", "description": "编程语言", "required": False},
        ],
        "handler": prompt_code_review,
    },
    "debug_helper": {
        "name": "debug_helper",
        "description": "调试助手：分析错误信息并给出排查建议",
        "arguments": [
            {"name": "error_message", "description": "错误信息", "required": True},
            {"name": "context", "description": "上下文信息", "required": False},
        ],
        "handler": prompt_debug_helper,
    },
}


def get_prompt_list() -> list:
    """获取提示模板列表。"""
    from mcp.types import Prompt
    prompts = []
    for name, info in PROMPT_REGISTRY.items():
        prompts.append(Prompt(
            name=info["name"],
            description=info["description"],
            arguments=info["arguments"],
        ))
    return prompts


def get_prompt(name: str, arguments: dict) -> dict:
    """获取指定提示模板的渲染结果。"""
    if name not in PROMPT_REGISTRY:
        return {"error": f"提示模板 '{name}' 不存在", "available": list(PROMPT_REGISTRY.keys())}

    info = PROMPT_REGISTRY[name]
    handler = info["handler"]

    try:
        content = handler(**arguments)
        return {
            "name": name,
            "content": content,
            "arguments_used": arguments,
        }
    except TypeError as e:
        return {"error": f"参数错误: {e}", "name": name}
    except Exception as e:
        return {"error": f"模板渲染错误: {e}", "name": name}