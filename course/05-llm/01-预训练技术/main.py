import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from clm_loss import run_clm_loss_demo
from fim import run_fim_demo
from schedulers import run_schedulers_demo
from gradient_clip import run_gradient_clip_demo
from chinchilla import run_chinchilla_demo


def main():
    print("=" * 60)
    print("课程：预训练技术 —— 代码演示")
    print("=" * 60)
    run_clm_loss_demo()
    print()
    run_fim_demo()
    print()
    run_schedulers_demo()
    print()
    run_gradient_clip_demo()
    print()
    run_chinchilla_demo()
    print("\n" + "=" * 60)
    print("总结")
    print("=" * 60)
    print("""
预训练核心技术：
1. CLM 损失: 自回归交叉熵，PPL = exp(loss)
2. FIM: PSM 排列引入双向能力
3. 学习率调度: Warmup + Cosine 退火
4. 梯度裁剪: 防止训练不稳定
5. Chinchilla 法则: D/N ≈ 20 计算最优
""")


if __name__ == "__main__":
    main()