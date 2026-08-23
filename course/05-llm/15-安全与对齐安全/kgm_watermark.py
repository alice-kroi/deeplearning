import torch
from typing import List, Tuple


def generate_watermark_key(vocab_size: int = 1000, gamma: float = 0.5) -> Tuple[torch.Tensor, torch.Tensor]:
    vocab = torch.arange(vocab_size)
    perm = torch.randperm(vocab_size)
    green_list = vocab[perm[:int(vocab_size * gamma)]]
    red_list = vocab[perm[int(vocab_size * gamma):]]
    return green_list, red_list


def detect_watermark(text_tokens: torch.Tensor, green_list: torch.Tensor,
                     red_list: torch.Tensor) -> float:
    green_count = 0
    red_count = 0
    for token in text_tokens[0]:
        if token.item() in green_list.tolist():
            green_count += 1
        elif token.item() in red_list.tolist():
            red_count += 1
    total = green_count + red_count
    if total == 0:
        return 0.0
    return green_count / total


def run_watermark():
    print("=" * 60)
    print("KGM 水印检测演示")
    print("=" * 60)
    torch.manual_seed(42)
    green, red = generate_watermark_key(vocab_size=200, gamma=0.5)
    tokens_watermarked = torch.randint(0, 100, (1, 50))
    tokens_clean = torch.randint(100, 200, (1, 50))
    wm_score = detect_watermark(tokens_watermarked, green, red)
    clean_score = detect_watermark(tokens_clean, green, red)
    print(f"含水文本水印分数: {wm_score:.4f}")
    print(f"清洁文本水印分数: {clean_score:.4f}")
    print("\nKGM: 基于关键词映射的文本水印")


if __name__ == "__main__":
    run_watermark()