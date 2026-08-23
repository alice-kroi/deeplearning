import re
from typing import List


def chunk_text(text: str, chunk_size: int = 100, overlap: int = 20) -> List[str]:
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size - overlap):
        chunk = " ".join(words[i:i + chunk_size])
        if chunk:
            chunks.append(chunk)
    return chunks


def run_chunker():
    print("=" * 60)
    print("文档分块演示")
    print("=" * 60)
    text = "这是一段很长的文本 " * 50
    chunks = chunk_text(text, chunk_size=10, overlap=2)
    print(f"原文长度: {len(text)} 字符")
    print(f"分块数量: {len(chunks)}")
    print(f"前 3 块: {chunks[:3]}")
    print("\n分块策略: 固定大小 + 重叠，保证上下文连贯")


if __name__ == "__main__":
    run_chunker()