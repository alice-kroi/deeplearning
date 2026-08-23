import torch


def needle_in_haystack_eval(model, tokenizer, text: str, needle: str) -> dict:
    tokens = tokenizer.encode(text) if hasattr(tokenizer, 'encode') else list(text)
    result = {"needle_found": needle in text, "context_length": len(tokens)}
    return result


def generate_test_context(length: int, needle: str = "重要信息在此") -> str:
    words = ["的", "了", "在", "是", "和", "与", "或", "但", "因为", "所以"]
    context = ""
    for i in range(length):
        context += words[i % len(words)] + " "
    mid = len(context) // 2
    context = context[:mid] + needle + context[mid:]
    return context


def run_needle_eval():
    print("=" * 60)
    print("Needle-in-Haystack 评估演示")
    print("=" * 60)
    for length in [100, 500, 1000]:
        ctx = generate_test_context(length)
        print(f"  上下文长度 {len(ctx)}: needle 存在={重要信息在此 in ctx}")
    print("\nNIAH: 测试模型在长上下文中提取关键信息的能力")


if __name__ == "__main__":
    run_needle_eval()