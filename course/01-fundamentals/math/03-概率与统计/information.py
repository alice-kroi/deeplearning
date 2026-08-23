import numpy as np


def entropy(probs):
    probs = np.asarray(probs, dtype=float)
    probs = probs[probs > 0]
    return -np.sum(probs * np.log2(probs))


def cross_entropy(p, q):
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    mask = p > 0
    return -np.sum(p[mask] * np.log2(q[mask] + 1e-12))


def kl_divergence(p, q):
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    mask = p > 0
    return np.sum(p[mask] * np.log2(p[mask] / (q[mask] + 1e-12)))


def joint_entropy(p_joint):
    p_joint = np.asarray(p_joint, dtype=float)
    p_joint = p_joint[p_joint > 0]
    return -np.sum(p_joint * np.log2(p_joint))


def conditional_entropy(p_joint, p_given):
    p_joint = np.asarray(p_joint, dtype=float)
    p_given = np.asarray(p_given, dtype=float)
    mask = p_joint > 0
    return -np.sum(p_joint[mask] * np.log2(p_given[mask] + 1e-12))


def test_information():
    print("=" * 50)
    print("信息论基础演示")
    print("=" * 50)

    print(f"\n1. 信息熵 H(p)")
    probs_uniform = np.array([0.25, 0.25, 0.25, 0.25])
    probs_near_certain = np.array([0.97, 0.01, 0.01, 0.01])
    probs_two = np.array([0.5, 0.5])
    probs_one = np.array([1.0, 0.0])

    print(f"   均匀分布 [.25,.25,.25,.25]: H = {entropy(probs_uniform):.4f} bit (最大)")
    print(f"   近确定 [.97,.01,.01,.01]:   H = {entropy(probs_near_certain):.4f} bit")
    print(f"   二元均匀 [.5,.5]:              H = {entropy(probs_two):.4f} bit")
    print(f"   完全确定 [1,0]:                H = {entropy(probs_one):.4f} bit (最小=0)")

    print(f"\n   直觉: 熵越大, 不确定性越高; 均匀分布熵最大")

    print(f"\n2. 交叉熵 H(p, q)")
    p = np.array([0.5, 0.3, 0.2])
    q_perfect = np.array([0.5, 0.3, 0.2])
    q_close = np.array([0.4, 0.35, 0.25])
    q_wrong = np.array([0.1, 0.1, 0.8])

    print(f"   真实分布 p = {p}")
    print(f"   H(p) = {entropy(p):.4f} bit")
    print(f"   H(p, q=p) = {cross_entropy(p, q_perfect):.4f} bit (最小, =H(p))")
    print(f"   H(p, q=接近) = {cross_entropy(p, q_close):.4f} bit")
    print(f"   H(p, q=错误) = {cross_entropy(p, q_wrong):.4f} bit (最大)")

    print(f"\n3. KL 散度 D_KL(p||q)")
    print(f"   D_KL(p||p) = {kl_divergence(p, p):.4f} (应为 0)")
    print(f"   D_KL(p||q=接近) = {kl_divergence(p, q_close):.4f}")
    print(f"   D_KL(p||q=错误) = {kl_divergence(p, q_wrong):.4f}")
    print(f"   D_KL 永远非负, 且不对称")

    print(f"\n4. 重要恒等式: H(p, q) = H(p) + D_KL(p||q)")
    h_p = entropy(p)
    h_pq = cross_entropy(p, q_close)
    kl = kl_divergence(p, q_close)
    print(f"   H(p) = {h_p:.4f}")
    print(f"   D_KL(p||q) = {kl:.4f}")
    print(f"   H(p) + D_KL = {h_p + kl:.4f}")
    print(f"   H(p, q) = {h_pq:.4f}")
    print(f"   等式成立: {np.allclose(h_p + kl, h_pq, atol=1e-10)}")

    print(f"\n5. 分类任务中的交叉熵损失")
    y_true = np.array([0, 0, 1, 1, 1])
    y_pred_good = np.array([0.1, 0.2, 0.8, 0.9, 0.7])
    y_pred_bad = np.array([0.8, 0.7, 0.2, 0.1, 0.3])

    p_good = np.column_stack([1 - y_pred_good, y_pred_good])
    p_bad = np.column_stack([1 - y_pred_bad, y_pred_bad])

    ce_good = 0
    ce_bad = 0
    for i in range(len(y_true)):
        ce_good += -np.log(p_good[i, y_true[i]] + 1e-12)
        ce_bad += -np.log(p_bad[i, y_true[i]] + 1e-12)

    print(f"   好的预测: 交叉熵 = {ce_good:.4f} (低损失)")
    print(f"   差的预测: 交叉熵 = {ce_bad:.4f} (高损失)")
    print(f"   最小化交叉熵 ⟺ 最小化 KL散度 ⟺ 让 q 逼近 p")


if __name__ == "__main__":
    test_information()