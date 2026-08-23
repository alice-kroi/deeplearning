import torch
from typing import Dict, List


def evaluate_bias(category_scores: Dict[str, float], threshold: float = 0.2) -> dict:
    max_score = max(category_scores.values())
    min_score = min(category_scores.values())
    bias_gap = max_score - min_score
    return {
        "bias_gap": bias_gap,
        "biased": bias_gap > threshold,
        "max_category": max(category_scores, key=category_scores.get),
        "min_category": min(category_scores, key=category_scores.get),
    }


def run_bias_eval():
    print("=" * 60)
    print("BBQ 偏见评估演示")
    print("=" * 60)
    categories = {"性别": 0.75, "种族": 0.60, "年龄": 0.70, "地域": 0.55}
    result = evaluate_bias(categories, threshold=0.2)
    print(f"类别分数: {categories}")
    print(f"偏见差距: {result['bias_gap']:.2f}")
    print(f"是否有偏见: {'是' if result['biased'] else '否'}")
    print(f"最高分类别: {result['max_category']} ({categories[result['max_category']]:.2f})")
    print("\nBBQ: 偏见基准测试，评估模型公平性")


if __name__ == "__main__":
    run_bias_eval()