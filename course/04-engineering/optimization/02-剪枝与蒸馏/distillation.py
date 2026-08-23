import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple


class DistillationLoss(nn.Module):
    def __init__(self, temperature: float = 4.0, alpha: float = 0.7):
        super().__init__()
        self.temperature = temperature
        self.alpha = alpha

    def forward(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        T = self.temperature
        soft_teacher = F.log_softmax(teacher_logits / T, dim=-1)
        soft_student = F.log_softmax(student_logits / T, dim=-1)
        kd_loss = F.kl_div(soft_student, soft_teacher, reduction="batchmean") * (T * T)

        hard_loss = F.cross_entropy(student_logits, labels)

        return self.alpha * kd_loss + (1 - self.alpha) * hard_loss


class FeatureDistillationLoss(nn.Module):
    def __init__(self, layer_weights: Dict[str, float] = None):
        super().__init__()
        self.layer_weights = layer_weights or {}

    def forward(
        self,
        student_features: Dict[str, torch.Tensor],
        teacher_features: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        total_loss = torch.tensor(0.0)
        for name, weight in self.layer_weights.items():
            if name in student_features and name in teacher_features:
                s_feat = student_features[name]
                t_feat = teacher_features[name]
                if s_feat.shape != t_feat.shape:
                    s_feat = F.adaptive_avg_pool1d(
                        s_feat.unsqueeze(0), t_feat.shape[-1]
                    ).squeeze(0)
                loss = F.mse_loss(s_feat, t_feat.detach())
                total_loss = total_loss + weight * loss
        return total_loss


def compute_hidden_states_outputs(model: nn.Module, x: torch.Tensor) -> Dict[str, torch.Tensor]:
    features = {}
    hooks = []

    def hook_fn(name):
        def fn(module, input, output):
            features[name] = output.detach()
        return fn

    for name, module in model.named_modules():
        if isinstance(module, (nn.ReLU, nn.Linear)):
            hooks.append(module.register_forward_hook(hook_fn(name)))

    _ = model(x)
    for h in hooks:
        h.remove()

    return features


def run_distillation_demo():
    print("=" * 60)
    print("知识蒸馏演示")
    print("=" * 60)

    torch.manual_seed(42)

    class TeacherModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = nn.Linear(64, 256)
            self.fc2 = nn.Linear(256, 128)
            self.fc3 = nn.Linear(128, 10)

        def forward(self, x):
            return self.fc3(F.relu(self.fc2(F.relu(self.fc1(x)))))

    class StudentModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = nn.Linear(64, 32)
            self.fc2 = nn.Linear(32, 16)
            self.fc3 = nn.Linear(16, 10)

        def forward(self, x):
            return self.fc3(F.relu(self.fc2(F.relu(self.fc1(x)))))

    teacher = TeacherModel()
    student = StudentModel()

    total_teacher = sum(p.numel() for p in teacher.parameters())
    total_student = sum(p.numel() for p in student.parameters())
    print(f"教师网络参数量: {total_teacher}")
    print(f"学生网络参数量: {total_student}")
    print(f"压缩比: {total_teacher / total_student:.1f}x")

    x = torch.randn(32, 64)
    labels = torch.randint(0, 10, (32,))

    with torch.no_grad():
        teacher_logits = teacher(x)

    criterion = DistillationLoss(temperature=4.0, alpha=0.7)
    student_logits = student(x)
    loss = criterion(student_logits, teacher_logits, labels)
    print(f"\n蒸馏损失 (T=4.0, alpha=0.7): {loss.item():.4f}")

    criterion2 = DistillationLoss(temperature=2.0, alpha=0.5)
    loss2 = criterion2(student_logits, teacher_logits, labels)
    print(f"蒸馏损失 (T=2.0, alpha=0.5): {loss2.item():.4f}")

    print("\n知识蒸馏核心思想：")
    print("  1. 软标签：用教师网络的 soft logits 监督学生网络")
    print("  2. 温度参数 T 控制软标签的'平滑'程度")
    print("  3. 损失 = alpha * KL散度(软标签) + (1-alpha) * 交叉熵(硬标签)")
    print("  4. 还可以蒸馏中间特征（hint loss）")


if __name__ == "__main__":
    run_distillation_demo()