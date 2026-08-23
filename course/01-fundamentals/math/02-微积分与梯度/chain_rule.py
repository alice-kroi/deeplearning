import numpy as np


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))


def sigmoid_derivative(z):
    s = sigmoid(z)
    return s * (1 - s)


def chain_rule_demo():
    print("=" * 50)
    print("链式法则演示")
    print("=" * 50)

    print(f"\n示例: 复合函数 L = σ(w·x + b)")
    print(f"  其中 σ 是 sigmoid 函数")
    print(f"  前向: x → z = w·x + b → a = σ(z) → L = loss(a)")

    w = np.array([1.5, -0.8])
    x = np.array([2.0, 1.0])
    b = 0.5
    y_true = 1

    z = np.dot(w, x) + b
    a = sigmoid(z)
    loss = -y_true * np.log(a + 1e-12) - (1 - y_true) * np.log(1 - a + 1e-12)

    print(f"\n前向传播:")
    print(f"  z = w·x + b = {np.dot(w, x):.4f} + {b} = {z:.4f}")
    print(f"  a = σ(z) = {a:.4f}")
    print(f"  L = BCE 损失 = {loss:.4f}")

    dL_da = (a - y_true) / (a * (1 - a) + 1e-12)
    da_dz = sigmoid_derivative(z)
    dz_dw = x
    dz_db = 1.0

    dL_dz = dL_da * da_dz
    dL_dw = dL_dz * dz_dw
    dL_db = dL_dz * dz_db

    print(f"\n反向传播 (链式法则):")
    print(f"  ∂L/∂a = {dL_da:.4f}")
    print(f"  ∂a/∂z = σ'(z) = {da_dz:.4f}")
    print(f"  ∂L/∂z = ∂L/∂a · ∂a/∂z = {dL_dz:.4f}")
    print(f"  ∂z/∂w = x = {dz_dw}")
    print(f"  ∂L/∂w = ∂L/∂z · ∂z/∂w = {dL_dw}")
    print(f"  ∂L/∂b = ∂L/∂z · ∂z/∂b = {dL_db:.4f}")

    print(f"\n验证: 用数值梯度检验")

    def loss_fn(w1, w2):
        w_vec = np.array([w1, w2])
        z_val = np.dot(w_vec, x) + b
        a_val = sigmoid(z_val)
        return -y_true * np.log(a_val + 1e-12) - (1 - y_true) * np.log(1 - a_val + 1e-12)

    eps = 1e-5
    for i, name in enumerate(["w1", "w2", "b"]):
        if i < 2:
            params = w.copy()
            params[i] += eps
            loss_plus = loss_fn(params[0], params[1])
            params[i] -= 2 * eps
            loss_minus = loss_fn(params[0], params[1])
            numerical_grad = (loss_plus - loss_minus) / (2 * eps)
            analytical = dL_dw[i]
        else:
            b_plus = b + eps
            b_minus = b - eps
            z_plus = np.dot(w, x) + b_plus
            z_minus = np.dot(w, x) + b_minus
            a_plus = sigmoid(z_plus)
            a_minus = sigmoid(z_minus)
            loss_plus = -y_true * np.log(a_plus + 1e-12) - (1 - y_true) * np.log(1 - a_plus + 1e-12)
            loss_minus = -y_true * np.log(a_minus + 1e-12) - (1 - y_true) * np.log(1 - a_minus + 1e-12)
            numerical_grad = (loss_plus - loss_minus) / (2 * eps)
            analytical = dL_db
        print(f"  ∂L/∂{name}: 解析={analytical:.6f}, 数值={numerical_grad:.6f}, "
              f"误差={abs(analytical - numerical_grad):.2e}")

    print(f"\n三层链式法则示例: L = f(g(h(x)))")
    print(f"  若 L = f(g(h(x))), 则:")
    print(f"  ∂L/∂x = ∂L/∂f · ∂f/∂g · ∂g/∂h · ∂h/∂x")
    print(f"  这就是反向传播的数学基础: 从输出端反向逐层计算梯度")


if __name__ == "__main__":
    chain_rule_demo()