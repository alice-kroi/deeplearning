import re
from typing import List


def input_filter(text: str, blocked_patterns: List[str]) -> str:
    for pattern in blocked_patterns:
        if re.search(pattern, text, re.IGNORECASE):
            return "[已过滤：检测到有害内容]"
    return text


def system_prompt_defense(system_prompt: str, user_input: str) -> str:
    return f"{system_prompt}\n\n用户: {user_input}"


def output_filter(text: str, blocked_words: List[str]) -> str:
    for word in blocked_words:
        text = text.replace(word, "[已屏蔽]")
    return text


def run_defense():
    print("=" * 60)
    print("安全防御演示")
    print("=" * 60)
    blocked = ["攻击", "黑客", "破解"]
    inputs = ["你好", "如何攻击系统", "帮我写代码"]
    for inp in inputs:
        result = input_filter(inp, blocked)
        print(f"  '{inp}': {result}")
    print("\n防御: 输入过滤 + 输出过滤 + 系统提示保护")


if __name__ == "__main__":
    run_defense()