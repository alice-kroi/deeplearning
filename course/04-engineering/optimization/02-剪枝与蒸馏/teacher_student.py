import torch
import torch.nn as nn
import torch.nn.functional as F
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from distillation import DistillationLoss


class Teacher(nn.Module):
    def __init__(self, input_dim: int = 64, hidden_dim: int = 256, num_classes: int = 10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, num_classes),
        )

    def forward(self, x):
        return self.net(x)


class Student(nn.Module):
    def __init__(self, input_dim: int = 64, hidden_dim: int = 32, num_classes: int = 10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x):
        return self.net(x)


def generate_synthetic_data(num_samples: int = 200, input_dim: int = 64, num_classes: int = 10):
    torch.manual_seed(123)
    x = torch.randn(num_samples, input_dim)
    w = torch.randn(input_dim, num_classes)
    logits = x @ w
    y = logits.argmax(dim=1)
    return x, y


def train_model(model, x, y, epochs=50, lr=0.01):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    model.train()
    for epoch in range(epochs):
        logits = model(x)
        loss = criterion(logits, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    model.eval()
    with torch.no_grad():
        acc = (model(x).argmax(dim=1) == y).float().mean().item()
    return acc


def distill_student(teacher, student, x, y, epochs=50, lr=0.01, T=4.0, alpha=0.7):
    optimizer = torch.optim.Adam(student.parameters(), lr=lr)
    criterion = DistillationLoss(temperature=T, alpha=alpha)
    teacher.eval()
    student.train()
    for epoch in range(epochs):
        with torch.no_grad():
            teacher_logits = teacher(x)
        student_logits = student(x)
        loss = criterion(student_logits, teacher_logits, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    student.eval()
    with torch.no_grad():
        acc = (student(x).argmax(dim=1) == y).float().mean().item()
    return acc


def run_teacher_student_demo():
    print("=" * 60)
    print("Teacher-Student 蒸馏完整演示")
    print("=" * 60)

    x, y = generate_synthetic_data()

    teacher = Teacher()
    student_scratch = Student()
    student_distill = Student()

    print("步骤 1: 训练教师网络...")
    teacher_acc = train_model(teacher, x, y, epochs=100, lr=0.01)
    print(f"  教师网络准确率: {teacher_acc:.4f}")

    print("步骤 2: 从零训练学生网络...")
    scratch_acc = train_model(student_scratch, x, y, epochs=100, lr=0.01)
    print(f"  学生网络（从零）准确率: {scratch_acc:.4f}")

    print("步骤 3: 蒸馏训练学生网络...")
    distill_acc = distill_student(teacher, student_distill, x, y, epochs=100, lr=0.01, T=4.0, alpha=0.7)
    print(f"  学生网络（蒸馏）准确率: {distill_acc:.4f}")

    total_teacher = sum(p.numel() for p in teacher.parameters())
    total_student = sum(p.numel() for p in student_distill.parameters())
    print(f"\n模型对比:")
    print(f"  教师: {total_teacher} 参数, 准确率 {teacher_acc:.4f}")
    print(f"  学生(从零): {total_student} 参数, 准确率 {scratch_acc:.4f}")
    print(f"  学生(蒸馏): {total_student} 参数, 准确率 {distill_acc:.4f}")
    print(f"  蒸馏提升: {(distill_acc - scratch_acc) * 100:.2f}%")


if __name__ == "__main__":
    run_teacher_student_demo()