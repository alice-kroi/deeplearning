import torch
import torch.nn as nn
import torch.nn.functional as F


def baseline_autoregressive_decode(model: nn.Module, prompt: torch.Tensor,
                                   max_new_tokens: int = 20) -> torch.Tensor:
    generated = prompt.clone()
    model.eval()
    with torch.no_grad():
        for _ in range(max_new_tokens):
            logits = model(generated)
            next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            generated = torch.cat([generated, next_token], dim=1)
    return generated


def run_baseline_decode():
    print("=" * 60)
    print("基线自回归解码演示")
    print("=" * 60)

    torch.manual_seed(42)
    model = nn.Sequential(
        nn.Embedding(100, 32),
        nn.TransformerEncoderLayer(32, 2, batch_first=True),
        nn.TransformerEncoder(nn.TransformerEncoderLayer(32, 2, batch_first=True), num_layers=1),
        nn.Linear(32, 100),
    )

    prompt = torch.randint(0, 100, (1, 5))
    result = baseline_autoregressive_decode(model, prompt, max_new_tokens=10)
    print(f"输入: {prompt[0].tolist()}")
    print(f"输出: {result[0].tolist()}")
    print(f"生成长度: {result.shape[1]}")
    print("\n基线解码: 逐 token 生成，速度慢")


if __name__ == "__main__":
    run_baseline_decode()