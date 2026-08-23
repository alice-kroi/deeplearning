import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple


class L1StructuredPruner:
    def __init__(self, model: nn.Module, prune_ratio: float = 0.3):
        self.model = model
        self.prune_ratio = prune_ratio
        self.pruned_layers: Dict[str, List[int]] = {}

    def compute_importance(self, module: nn.Linear) -> torch.Tensor:
        return module.weight.abs().sum(dim=1)

    def prune_layer(self, layer_name: str, module: nn.Linear):
        importance = self.compute_importance(module)
        keep_count = max(1, int(module.out_features * (1 - self.prune_ratio)))
        _, keep_indices = torch.topk(importance, keep_count)
        keep_indices, _ = torch.sort(keep_indices)
        pruned_weight = module.weight[keep_indices]
        pruned_bias = module.bias[keep_indices] if module.bias is not None else None
        module.weight = nn.Parameter(pruned_weight)
        if pruned_bias is not None:
            module.bias = nn.Parameter(pruned_bias)
        module.out_features = keep_count
        self.pruned_layers[layer_name] = keep_indices.tolist()
        return keep_count

    def prune_model(self) -> Dict[str, int]:
        result = {}
        for name, module in self.model.named_modules():
            if isinstance(module, nn.Linear) and module.out_features > 1:
                new_out = self.prune_layer(name, module)
                result[name] = new_out
        return result


class L1UnstructuredPruner:
    def __init__(self, model: nn.Module, prune_ratio: float = 0.3):
        self.model = model
        self.prune_ratio = prune_ratio

    def prune(self):
        for name, module in self.model.named_modules():
            if isinstance(module, nn.Linear):
                self._prune_linear(module)

    def _prune_linear(self, module: nn.Linear):
        weight = module.weight.data.abs()
        threshold = torch.quantile(weight.flatten(), self.prune_ratio)
        mask = (weight > threshold).float()
        module.weight.data *= mask


class LotteryTicketPruner:
    def __init__(self, model: nn.Module, prune_ratio: float = 0.5, rewind_epochs: int = 5):
        self.model = model
        self.prune_ratio = prune_ratio
        self.rewind_epochs = rewind_epochs
        self.original_weights: Dict[str, torch.Tensor] = {}

    def save_initial_weights(self):
        for name, param in self.model.named_parameters():
            self.original_weights[name] = param.data.clone()

    def prune_and_rewind(self):
        for name, module in self.model.named_modules():
            if isinstance(module, nn.Linear):
                w = module.weight.data.abs()
                threshold = torch.quantile(w.flatten(), self.prune_ratio)
                mask = (w > threshold).float()
                module.weight.data *= mask
        for name, param in self.model.named_parameters():
            if name in self.original_weights:
                param.data.copy_(self.original_weights[name])
                mask = (param.data.abs() > 0).float()
                param.data *= mask


def run_pruning_demo():
    print("=" * 60)
    print("剪枝技术演示")
    print("=" * 60)

    torch.manual_seed(42)

    class SimpleModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = nn.Linear(64, 128)
            self.fc2 = nn.Linear(128, 64)
            self.fc3 = nn.Linear(64, 10)

        def forward(self, x):
            x = F.relu(self.fc1(x))
            x = F.relu(self.fc2(x))
            return self.fc3(x)

    model = SimpleModel()
    total_before = sum(p.numel() for p in model.parameters())
    print(f"剪枝前参数量: {total_before}")

    pruner = L1StructuredPruner(model, prune_ratio=0.3)
    result = pruner.prune_model()
    total_after = sum(p.numel() for p in model.parameters())
    print(f"结构化剪枝 (30%) 后:")
    for name, out_feat in result.items():
        print(f"  {name}: -> {out_feat} 输出通道")
    print(f"剪枝后参数量: {total_after}")
    print(f"压缩比: {total_before / total_after:.2f}x")

    model2 = SimpleModel()
    total_before2 = sum(p.numel() for p in model2.parameters())
    pruner2 = L1UnstructuredPruner(model2, prune_ratio=0.3)
    pruner2.prune()
    total_after2 = sum(p.numel() for p in model2.parameters())
    zero_count = sum((p == 0).sum().item() for p in model2.parameters())
    print(f"\n非结构化剪枝 (30%):")
    print(f"  参数量不变: {total_before2} -> {total_after2}")
    print(f"  零值参数: {zero_count} ({zero_count / total_before2 * 100:.1f}%)")

    print("\n剪枝核心思想：")
    print("  1. 结构化剪枝：剪掉整个通道，实际压缩模型")
    print("  2. 非结构化剪枝：将权重置零，产生稀疏矩阵")
    print("  3. 彩票假说：稀疏子网络独立训练可达到同等精度")


if __name__ == "__main__":
    run_pruning_demo()