import torch
import torch.nn as nn


def merge_lora_weights(base_model: nn.Module, lora_model: nn.Module, alpha: float = 1.0):
    base_state = base_model.state_dict()
    merged_state = {}
    for name, param in lora_model.named_parameters():
        if "lora_A" in name:
            base_name = name.replace(".lora_A", "")
            b_key = base_name + ".weight"
            if b_key in base_state:
                lora_b = dict(lora_model.named_parameters())[base_name + ".lora_B"]
                delta = (param.data @ lora_b.data) * alpha
                merged_state[b_key] = base_state[b_key] + delta.t()
            else:
                merged_state[name] = param.data
        elif "lora_B" not in name:
            merged_state[name] = param.data
    base_model.load_state_dict(merged_state, strict=False)
    return base_model


def verify_merge(base: nn.Module, merged: nn.Module, test_input: torch.Tensor):
    with torch.no_grad():
        out_base = base(test_input)
        out_merged = merged(test_input)
    diff = (out_base - out_merged).abs().max().item()
    print(f"合并后最大差异: {diff:.6f}")
    return diff < 0.01


def run_merge_weights_demo():
    print("=" * 60)
    print("权重合并演示")
    print("=" * 60)

    torch.manual_seed(42)
    base = nn.Linear(64, 64)
    lora_a = nn.Parameter(torch.randn(64, 4) * 0.1)
    lora_b = nn.Parameter(torch.randn(4, 64) * 0.1)

    x = torch.randn(4, 64)
    out_base = base(x)

    merged_weight = base.weight.data + (lora_a @ lora_b).t()
    merged = nn.Linear(64, 64)
    merged.weight.data.copy_(merged_weight)

    out_merged = merged(x)
    diff = (out_base - out_merged).abs().max().item()
    print(f"合并前后输出差异: {diff:.6f}")

    print("\n权重合并: 将 LoRA 权重合并回基础模型，推理零开销")


if __name__ == "__main__":
    run_merge_weights_demo()