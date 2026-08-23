import torch
import torch.nn as nn
import torch.nn.functional as F


def speculative_decode(target_model: nn.Module, draft_model: nn.Module,
                      prompt: torch.Tensor, max_new_tokens: int = 20,
                      num_speculative: int = 4) -> torch.Tensor:
    generated = prompt.clone()
    target_model.eval()
    draft_model.eval()
    with torch.no_grad():
        while generated.shape[1] < prompt.shape[1] + max_new_tokens:
            draft_tokens = []
            draft_input = generated
            for _ in range(num_speculative):
                d_logits = draft_model(draft_input)
                next_tok = d_logits[:, -1, :].argmax(dim=-1, keepdim=True)
                draft_tokens.append(next_tok)
                draft_input = torch.cat([draft_input, next_tok], dim=1)
            draft_seq = torch.cat(draft_tokens, dim=1) if draft_tokens else torch.zeros(generated.shape[0], 0, dtype=torch.long)
            full_seq = torch.cat([generated, draft_seq], dim=1)
            t_logits = target_model(full_seq)
            t_probs = F.softmax(t_logits[:, -num_speculative-1:-1, :], dim=-1)
            accepted = 0
            for i in range(num_speculative):
                draft_tok = draft_seq[:, i].item()
                if torch.rand(1).item() < t_probs[0, i, draft_tok].item():
                    accepted += 1
                else:
                    break
            if accepted > 0:
                generated = torch.cat([generated, draft_seq[:, :accepted]], dim=1)
            else:
                next_tok = t_logits[:, -num_speculative-1, :].argmax(dim=-1, keepdim=True)
                generated = torch.cat([generated, next_tok], dim=1)
            if generated.shape[1] >= prompt.shape[1] + max_new_tokens:
                break
    return generated


def run_speculative():
    print("=" * 60)
    print("投机解码演示")
    print("=" * 60)

    torch.manual_seed(42)
    target = nn.Sequential(nn.Embedding(100, 32), nn.TransformerEncoder(nn.TransformerEncoderLayer(32, 2, batch_first=True), num_layers=2), nn.Linear(32, 100))
    draft = nn.Sequential(nn.Embedding(100, 16), nn.TransformerEncoder(nn.TransformerEncoderLayer(16, 2, batch_first=True), num_layers=1), nn.Linear(16, 100))

    prompt = torch.randint(0, 100, (1, 3))
    result = speculative_decode(target, draft, prompt, max_new_tokens=8, num_speculative=3)
    print(f"输入: {prompt[0].tolist()}")
    print(f"输出: {result[0].tolist()}")
    print("\n投机解码: 小模型预生成，大模型验证，加速推理")


if __name__ == "__main__":
    run_speculative()