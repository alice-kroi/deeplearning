"""剪枝与知识蒸馏演示。

本脚本演示：
1. 非结构化剪枝（随机置零权重）与结构化剪枝（整通道置零）
2. 使用 torch.nn.utils.prune 进行剪枝
3. 剪枝前后稀疏度与输出对比
4. 知识蒸馏：教师模型 → 学生模型，使用软标签 + 温度

运行：python 02-剪枝与蒸馏.py
"""

import math
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.utils.prune as prune


# ============================================================
# 一、定义教师模型与学生模型
# ============================================================

class TeacherNet(nn.Module):
    """教师模型：较大容量，用于产生软标签。"""

    def __init__(self, in_dim=10, out_dim=2):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, 64)
        self.fc2 = nn.Linear(64, 32)
        self.fc3 = nn.Linear(32, out_dim)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)


class StudentNet(nn.Module):
    """学生模型：较小容量，通过蒸馏学习。"""

    def __init__(self, in_dim=10, out_dim=2):
        super().__init__()
        # 学生模型隐藏层更小
        self.fc1 = nn.Linear(in_dim, 16)
        self.fc2 = nn.Linear(16, out_dim)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        return self.fc2(x)


# ============================================================
# 二、非结构化剪枝与结构化剪枝
# ============================================================

def count_zero_sparsity(module: nn.Module) -> float:
    """计算模块权重的稀疏度（0 占比）。"""
    w = module.weight
    zeros = (w == 0).sum().item()
    total = w.numel()
    return zeros / total


def demo_unstructured_pruning():
    """非结构化剪枝：按幅值把最小的权重置零。"""
    print("=" * 60)
    print("一、非结构化剪枝（L1 非结构化）")
    print("=" * 60)

    torch.manual_seed(0)
    model = TeacherNet()
    model.eval()

    # 剪枝前稀疏度
    print(f"剪枝前 fc1 稀疏度: {count_zero_sparsity(model.fc1):.4f}")

    # 用 torch.nn.utils.prune 做非结构化 L1 剪枝，剪掉 50% 权重
    amount = 0.5
    prune.l1_unstructured(model.fc1, name="weight", amount=amount)

    print(f"剪枝后 fc1 稀疏度: {count_zero_sparsity(model.fc1):.4f}")
    print(f"  fc1 权重总数: {model.fc1.weight.numel()}")
    print(f"  被置零数量: {(model.fc1.weight == 0).sum().item()}")

    # prune 会添加 weight_mask 作为 buffer，并保留原始 weight
    print(f"\n  fc1 是否有 weight_orig: {hasattr(model.fc1, 'weight_orig')}")
    print(f"  fc1 是否有 weight_mask: {hasattr(model.fc1, 'weight_mask')}")

    # 固化剪枝：移除 mask，把 0 写回 weight
    prune.remove(model.fc1, "weight")
    print(f"  remove 后是否有 weight_orig: {hasattr(model.fc1, 'weight_orig')}")
    print(f"  固化后 fc1 稀疏度: {count_zero_sparsity(model.fc1):.4f}")
    print("✅ 非结构化剪枝：单个权重置零，不改变网络结构")
    print()


def demo_structured_pruning():
    """结构化剪枝：整行/整通道置零，可真正减少计算量。"""
    print("=" * 60)
    print("二、结构化剪枝（按通道/行 L2）")
    print("=" * 60)

    torch.manual_seed(0)
    model = TeacherNet()
    model.eval()

    print(f"剪枝前 fc1 稀疏度: {count_zero_sparsity(model.fc1):.4f}")
    print(f"  fc1 权重形状: {model.fc1.weight.shape}  (out_features, in_features)")

    # 结构化剪枝：按输出维度(行)剪枝，amount=0.5 表示剪掉 50% 的输出神经元
    prune.ln_structured(model.fc1, name="weight", amount=0.5, n=2, dim=0)

    print(f"剪枝后 fc1 稀疏度: {count_zero_sparsity(model.fc1):.4f}")

    # 检查哪些行被整体置零
    row_norms = model.fc1.weight.norm(p=2, dim=1)
    zero_rows = (row_norms == 0).sum().item()
    total_rows = row_norms.shape[0]
    print(f"  整行被置零: {zero_rows}/{total_rows} 行")
    print("✅ 结构化剪枝：整行置零，对应神经元可被移除，真正减少计算量")
    print()


# ============================================================
# 三、知识蒸馏：软标签 + 温度
# ============================================================

def distillation_loss(student_logits, teacher_logits, temperature=4.0, alpha=0.7):
    """知识蒸馏损失 = α * 软标签 KL 散失 + (1-α) * 硬标签交叉熵。

    软标签：用温度 T 对 logits 缩放后再 softmax，得到更平滑的概率分布，
    携带类间相似度信息（"暗知识"）。
    """
    # 软标签损失：教师与学生在温度 T 下的 KL 散度
    soft_teacher = F.softmax(teacher_logits / temperature, dim=1)
    soft_student = F.log_softmax(student_logits / temperature, dim=1)
    # KL(teacher || student)，乘 T^2 保持梯度量级
    kl_loss = F.kl_div(soft_student, soft_teacher, reduction="batchmean") * (temperature ** 2)

    # 硬标签损失：学生与真实标签的交叉熵（此处用教师 argmax 作为伪标签演示）
    hard_labels = teacher_logits.argmax(dim=1)
    ce_loss = F.cross_entropy(student_logits, hard_labels)

    return alpha * kl_loss + (1 - alpha) * ce_loss


def demo_knowledge_distillation():
    """知识蒸馏：训练学生模型模仿教师模型的输出。"""
    print("=" * 60)
    print("三、知识蒸馏（教师 → 学生）")
    print("=" * 60)

    torch.manual_seed(42)
    teacher = TeacherNet()
    teacher.eval()  # 教师不更新参数

    student_direct = StudentNet()  # 直接训练的学生（基线）
    student_distill = StudentNet()  # 蒸馏训练的学生

    # 生成假数据：二分类任务
    n_samples = 200
    X = torch.randn(n_samples, 10)
    # 真实标签由一个简单规则生成
    y = (X[:, 0] + X[:, 1] > 0).long()

    # 教师先在数据上"训练"几步（模拟已训练好的教师）
    print("预训练教师模型...")
    opt_t = torch.optim.Adam(teacher.parameters(), lr=0.01)
    for step in range(50):
        opt_t.zero_grad()
        logits = teacher(X)
        loss = F.cross_entropy(logits, y)
        loss.backward()
        opt_t.step()
    teacher.eval()
    with torch.no_grad():
        teacher_acc = (teacher(X).argmax(1) == y).float().mean().item()
    print(f"  教师模型准确率: {teacher_acc:.4f}")

    # --- 基线：学生直接用硬标签训练 ---
    print("\n训练基线学生模型（硬标签）...")
    opt_d = torch.optim.Adam(student_direct.parameters(), lr=0.01)
    for step in range(50):
        opt_d.zero_grad()
        logits = student_direct(X)
        loss = F.cross_entropy(logits, y)
        loss.backward()
        opt_d.step()
    student_direct.eval()
    with torch.no_grad():
        direct_acc = (student_direct(X).argmax(1) == y).float().mean().item()
    print(f"  基线学生准确率: {direct_acc:.4f}")

    # --- 蒸馏：学生用软标签 + 硬标签训练 ---
    print("\n训练蒸馏学生模型（软标签 + 硬标签）...")
    opt_k = torch.optim.Adam(student_distill.parameters(), lr=0.01)
    temperature = 4.0
    for step in range(50):
        opt_k.zero_grad()
        with torch.no_grad():
            teacher_logits = teacher(X)
        student_logits = student_distill(X)
        loss = distillation_loss(student_logits, teacher_logits,
                                  temperature=temperature, alpha=0.7)
        loss.backward()
        opt_k.step()
    student_distill.eval()
    with torch.no_grad():
        distill_acc = (student_distill(X).argmax(1) == y).float().mean().item()
    print(f"  蒸馏学生准确率: {distill_acc:.4f}")

    # 对比
    print(f"\n对比（参数量）:")
    t_params = sum(p.numel() for p in teacher.parameters())
    s_params = sum(p.numel() for p in student_distill.parameters())
    print(f"  教师: {t_params} 参数, 准确率 {teacher_acc:.4f}")
    print(f"  基线学生: {s_params} 参数, 准确率 {direct_acc:.4f}")
    print(f"  蒸馏学生: {s_params} 参数, 准确率 {distill_acc:.4f}")
    print("✅ 蒸馏让小模型借助教师的软标签学到更多'暗知识'，常优于同等容量直接训练")
    print()


# ============================================================
# 四、剪枝后微调演示
# ============================================================

def demo_prune_and_finetune():
    """剪枝后微调：恢复剪枝造成的精度损失。"""
    print("=" * 60)
    print("四、剪枝后微调（恢复精度）")
    print("=" * 60)

    torch.manual_seed(0)
    model = TeacherNet()
    model.eval()

    # 原始输出
    x = torch.randn(8, 10)
    with torch.no_grad():
        out_before = model(x)

    # 剪枝 30%
    prune.l1_unstructured(model.fc1, name="weight", amount=0.3)
    prune.remove(model.fc1, "weight")
    with torch.no_grad():
        out_after_prune = model(x)

    prune_diff = (out_before - out_after_prune).abs().mean().item()
    print(f"剪枝 30% 后输出平均差异: {prune_diff:.6f}")

    # 微调几步（用自身输出作为伪目标，演示恢复过程）
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    model.train()
    target = out_before.detach()
    for step in range(30):
        optimizer.zero_grad()
        out = model(x)
        loss = F.mse_loss(out, target)
        loss.backward()
        optimizer.step()
    model.eval()
    with torch.no_grad():
        out_after_ft = model(x)
    ft_diff = (out_before - out_after_ft).abs().mean().item()
    print(f"微调 30 步后输出平均差异: {ft_diff:.6f}")
    print("✅ 剪枝后微调可显著恢复因剪枝引入的输出偏差")
    print()


# ============================================================
# 主程序
# ============================================================

if __name__ == "__main__":
    print("剪枝与知识蒸馏演示\n")

    demo_unstructured_pruning()
    demo_structured_pruning()
    demo_knowledge_distillation()
    demo_prune_and_finetune()

    print("=" * 60)
    print("总结:")
    print("  - 非结构化剪枝置零单个权重，需稀疏矩阵支持才能加速")
    print("  - 结构化剪枝移除整个通道/神经元，可直接减少计算量")
    print("  - 知识蒸馏用教师软标签指导学生，小模型可获得更好性能")
    print("  - 剪枝后通常需要微调以恢复精度")
    print("=" * 60)
