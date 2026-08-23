import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import List, Optional


class PromptLLM(nn.Module):
    def __init__(self, vocab_size: int = 200, d_model: int = 64, num_heads: int = 2,
                 num_layers: int = 2, max_seq: int = 64):
        super().__init__()
        self.vocab_size = vocab_size
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_enc = nn.Parameter(torch.randn(1, max_seq, d_model))
        layer = nn.TransformerDecoderLayer(d_model, num_heads, dim_feedforward=256, batch_first=True)
        self.transformer = nn.TransformerDecoder(layer, num_layers)
        self.output = nn.Linear(d_model, vocab_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.shape[1]
        emb = self.embedding(x) + self.pos_enc[:, :seq_len, :]
        mask = nn.Transformer.generate_square_subsequent_mask(seq_len, device=x.device)
        decoded = self.transformer(emb, emb, tgt_mask=mask)
        return self.output(decoded)

    def generate(self, prompt: torch.Tensor, max_new_tokens: int = 20, temperature: float = 1.0) -> torch.Tensor:
        self.eval()
        generated = prompt.clone()
        with torch.no_grad():
            for _ in range(max_new_tokens):
                logits = self.forward(generated)
                logits = logits[:, -1, :] / temperature
                probs = F.softmax(logits, dim=-1)
                next_token = torch.multinomial(probs[0], 1).unsqueeze(0)
                generated = torch.cat([generated, next_token], dim=1)
        return generated


def create_prompt_llm() -> PromptLLM:
    torch.manual_seed(42)
    return PromptLLM(vocab_size=200, d_model=64, num_heads=2, num_layers=2)


def tokenize(text: str, max_len: int = 32) -> torch.Tensor:
    tokens = torch.tensor([ord(c) % 200 for c in text[:max_len]])
    if tokens.numel() < 1:
        tokens = torch.zeros(1, dtype=torch.long)
    return tokens.unsqueeze(0)


def run_llm_demo():
    print("=" * 60)
    print("提示工程 LLM 演示")
    print("=" * 60)
    llm = create_prompt_llm()
    prompt = tokenize("你好")
    result = llm.generate(prompt, max_new_tokens=8, temperature=0.8)
    print(f"输入: {prompt.shape}")
    print(f"输出: {result.shape}")
    print("\n此 LLM 用于提示工程演示")


if __name__ == "__main__":
    run_llm_demo()