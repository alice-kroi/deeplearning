import torch
from typing import List
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from templates import create_prompt_llm, tokenize


def chain_of_thoughts(llm, question: str, steps: int = 3) -> List[str]:
    prompt = tokenize(question)
    llm_outputs = []
    for step in range(steps):
        result = llm.generate(prompt, max_new_tokens=5, temperature=0.8)
        llm_outputs.append(f"步骤 {step+1}: 推理过程")
        prompt = result[:, -5:]
    return llm_outputs


def run_cot():
    print("=" * 60)
    print("Chain-of-Thoughts 演示")
    print("=" * 60)
    llm = create_prompt_llm()
    outputs = chain_of_thoughts(llm, "计算 15% 的 240", steps=3)
    for out in outputs:
        print(f"  {out}")
    print("\nCoT: 分步推理，提升复杂问题解决能力")


if __name__ == "__main__":
    run_cot()