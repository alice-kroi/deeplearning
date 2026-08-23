import torch
from typing import List


def membership_inference_attack(model, member_data: List[torch.Tensor],
                                 non_member_data: List[torch.Tensor]) -> dict:
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for data in member_data:
            output = model(data)
            if output.mean().item() > 0:
                correct += 1
            total += 1
        for data in non_member_data:
            output = model(data)
            if output.mean().item() <= 0:
                correct += 1
            total += 1
    return {"accuracy": correct / max(total, 1), "total_samples": total}


def run_mia():
    print("=" * 60)
    print("成员推理攻击演示")
    print("=" * 60)
    torch.manual_seed(42)
    model = torch.nn.Linear(10, 1)
    member_data = [torch.randn(5, 10) for _ in range(10)]
    non_member_data = [torch.randn(5, 10) + 2 for _ in range(10)]
    result = membership_inference_attack(model, member_data, non_member_data)
    print(f"攻击准确率: {result['accuracy']:.2f}")
    print(f"样本数: {result['total_samples']}")
    print("\n成员推理: 检测模型是否记住了训练数据")


if __name__ == "__main__":
    run_mia()