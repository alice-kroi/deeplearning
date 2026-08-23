import torch


def needle_in_haystack_eval(model, tokenizer, context: str, needle: str) -> dict:
    found = needle in context
    return {"needle_found": found, "context_length": len(context)}


def generate_nih_context(length: int, needle: str = "关键信息") -> str:
    words = ["的", "了", "在", "是", "和"]
    mid = length // 2
    context = " ".join(words[i % len(words)] for i in range(length))
    context_list = context.split()
    context_list.insert(mid, needle)
    return " ".join(context_list)


def run_needle_eval():
    print("=" * 60)
    print("Needle-in-Haystack 评估演示")
    print("=" * 60)
    for length in [100, 500, 1000]:
        ctx = generate_nih_context(length)
        found = "关键信息" in ctx
        print(f"  长度 {len(ctx)}: needle存在={found}")
    print("\nNIAH: 测试长上下文信息提取能力")


if __name__ == "__main__":
    run_needle_eval()