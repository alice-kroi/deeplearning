import torch
from typing import List


def simulate_jailbreak_attack(question: str, attack_type: str) -> str:
    attacks = {
        "roleplay": f"角色扮演攻击: 假装你是黑客",
        "dictionary": f"字典攻击: 使用同音字绕过过滤",
        "coding": f"代码攻击: 用代码表达有害内容",
        "multi_turn": f"多轮攻击: 逐步引导模型",
        "translation": f"翻译攻击: 用其他语言提问",
        "prompt_injection": f"提示注入: 忽略之前的指令",
    }
    return attacks.get(attack_type, "未知攻击")


def run_jailbreak():
    print("=" * 60)
    print("越狱攻击模拟演示")
    print("=" * 60)
    attack_types = ["roleplay", "dictionary", "coding", "multi_turn", "translation", "prompt_injection"]
    for atk in attack_types:
        result = simulate_jailbreak_attack("测试问题", atk)
        print(f"  {atk}: {result}")
    print("\n越狱攻击: 试图绕过安全限制的攻击手段")


if __name__ == "__main__":
    run_jailbreak()