import torch
from typing import List, Dict
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tools import create_small_llm


class ShortTermMemory:
    def __init__(self, max_items: int = 20):
        self.buffer: List[Dict] = []
        self.max_items = max_items

    def add(self, role: str, content: str):
        self.buffer.append({"role": role, "content": content})
        if len(self.buffer) > self.max_items:
            self.buffer.pop(0)

    def get_context(self) -> str:
        return "\n".join(f"{m['role']}: {m['content']}" for m in self.buffer)


class LongTermMemory:
    def __init__(self):
        self.store: Dict[str, str] = {}

    def store_memory(self, key: str, value: str):
        self.store[key] = value

    def retrieve(self, key: str) -> str:
        return self.store.get(key, "")


def run_memory():
    print("=" * 60)
    print("记忆机制演示")
    print("=" * 60)
    stm = ShortTermMemory(max_items=3)
    stm.add("用户", "我叫小明")
    stm.add("助手", "你好小明")
    stm.add("用户", "我喜欢编程")
    print(f"短期记忆上下文:\n{stm.get_context()}")
    ltm = LongTermMemory()
    ltm.store_memory("名字", "小明")
    ltm.store_memory("爱好", "编程")
    print(f"\n长期记忆: 名字={ltm.retrieve('名字')}, 爱好={ltm.retrieve('爱好')}")
    print("\n记忆: Agent 的短期和长期记忆")


if __name__ == "__main__":
    run_memory()