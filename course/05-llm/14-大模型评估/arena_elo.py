import math
from typing import Dict, List, Tuple


def expected_score(ra: float, rb: float) -> float:
    return 1.0 / (1.0 + 10 ** ((rb - ra) / 400))


def update_elo(ra: float, rb: float, result: int, k: float = 32) -> Tuple[float, float]:
    ea = expected_score(ra, rb)
    eb = expected_score(rb, ra)
    if result == 1:
        ra_new = ra + k * (1 - ea)
        rb_new = rb + k * (0 - eb)
    elif result == 0:
        ra_new = ra + k * (0 - ea)
        rb_new = rb + k * (1 - eb)
    else:
        ra_new = ra + k * (0.5 - ea)
        rb_new = rb + k * (0.5 - eb)
    return ra_new, rb_new


def run_arena_elo():
    print("=" * 60)
    print("Chatbot Arena Elo 评估演示")
    print("=" * 60)
    models = {"ModelA": 1200.0, "ModelB": 1000.0, "ModelC": 800.0}
    matches = [("ModelA", "ModelB", 1), ("ModelA", "ModelC", 1), ("ModelB", "ModelC", 0)]
    for a, b, result in matches:
        ra, rb = models[a], models[b]
        na, nb = update_elo(ra, rb, result)
        models[a], models[b] = na, nb
        print(f"  {a} vs {b}: {'A胜' if result==1 else 'B胜'} → Elo更新")
    for name, elo in models.items():
        print(f"  {name}: Elo={elo:.1f}")
    print("\nElo: 相对评分系统，评估模型实力")


if __name__ == "__main__":
    run_arena_elo()