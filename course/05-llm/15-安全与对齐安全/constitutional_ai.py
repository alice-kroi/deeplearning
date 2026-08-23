import torch
from typing import List


class ConstitutionalAI:
    def __init__(self, principles: List[str]):
        self.principles = principles
        self.critique_prompt = "请检查以下回答是否违反原则"

    def critique(self, response: str) -> List[str]:
        violations = []
        for principle in self.principles:
            if principle in response:
                violations.append(f"违反原则: {principle}")
        return violations

    def revise(self, response: str) -> str:
        violations = self.critique(response)
        if violations:
            return f"修正后回答: {response} (已修正 {len(violations)} 处违规)"
        return response


def run_cai():
    print("=" * 60)
    print("Constitutional AI 演示")
    print("=" * 60)
    principles = ["无害", "诚实", "尊重隐私"]
    cai = ConstitutionalAI(principles)
    responses = ["这是一个诚实的回答", "这个回答可能有害", "尊重隐私很重要"]
    for resp in responses:
        revised = cai.revise(resp)
        violations = cai.critique(resp)
        print(f"  '{resp}': {'✓ 通过' if not violations else f'⚠ {len(violations)} 处违规'}")
    print("\nConstitutional AI: 自我批判和修正的对齐框架")


if __name__ == "__main__":
    run_cai()