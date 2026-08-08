# -*- coding: utf-8 -*-
"""
Python 进阶 —— 配套代码
课程：programming/01-Python进阶
说明：演示面向对象、装饰器、生成器、类型注解、上下文管理器等进阶特性。
运行：python 01-Python进阶.py
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from functools import wraps
from typing import Callable, Iterable, Iterator, List, Optional, Tuple


def section(title: str) -> None:
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)


# ============================================================
# 1. 面向对象：类、继承、特殊方法
# ============================================================
section("1. 面向对象")


class Animal:
    """基类：演示封装与继承。"""

    def __init__(self, name: str, age: int) -> None:
        self.name = name
        self.age = age

    def speak(self) -> str:
        """由子类覆盖。"""
        raise NotImplementedError("子类必须实现 speak")

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name={self.name!r}, age={self.age})"

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Animal):
            return NotImplemented
        return self.name == other.name and self.age == other.age


class Dog(Animal):
    """子类：演示继承与多态。"""

    def __init__(self, name: str, age: int, breed: str) -> None:
        super().__init__(name, age)         # 调用父类构造器
        self.breed = breed

    def speak(self) -> str:
        return f"{self.name} 汪汪叫 🐕"

    def fetch(self) -> str:
        return f"{self.name}（{self.breed}）在捡球"


class Cat(Animal):
    def speak(self) -> str:
        return f"{self.name} 喵喵叫 🐱"


animals: List[Animal] = [Dog("旺财", 3, "金毛"), Cat("咪咪", 2), Dog("豆豆", 5, "柴犬")]
for a in animals:
    # 多态：同一接口 speak()，不同行为
    print(f"  {a!r:50s} → {a.speak()}")

# 特殊方法
dog1, dog2 = Dog("旺财", 3, "金毛"), Dog("旺财", 3, "拉布拉多")
print(f"  dog1 == dog2 (按 name/age 比较)? {dog1 == dog2}")

# 静态方法与类方法
print(f"  Dog 是 Animal 的子类? {issubclass(Dog, Animal)}")

# ============================================================
# 2. dataclass：简洁的数据类
# ============================================================
section("2. dataclass 数据类")


@dataclass
class TrainingConfig:
    """用 @dataclass 自动生成 __init__/__repr__/__eq__ 等。"""
    learning_rate: float = 1e-3
    batch_size: int = 32
    epochs: int = 10
    optimizer: str = "adam"
    tags: List[str] = field(default_factory=list)   # 可变默认值用 default_factory

    def describe(self) -> str:
        return f"lr={self.learning_rate}, bs={self.batch_size}, epochs={self.epochs}"


cfg1 = TrainingConfig(learning_rate=0.001, batch_size=64)
cfg2 = TrainingConfig(0.001, 64, 10, "adam")     # 等价写法
cfg1.tags.append("experiment-A")

print(f"  cfg1 = {cfg1}")
print(f"  cfg1.describe() = {cfg1.describe()}")
print(f"  cfg1 == cfg2 ? {cfg1 == cfg2}  (tags 不同所以不等)")
print(f"  cfg1.tags = {cfg1.tags}  cfg2.tags = {cfg2.tags}  (默认值隔离正确)")


# ============================================================
# 3. 装饰器：函数装饰器与类装饰器
# ============================================================
section("3. 装饰器")


def timer(func: Callable) -> Callable:
    """计时装饰器：测量函数执行时间。"""
    @wraps(func)   # 保留原函数的 __name__/__doc__
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        result = func(*args, **kwargs)
        elapsed = (time.perf_counter() - start) * 1000
        print(f"    [timer] {func.__name__} 耗时 {elapsed:.3f} ms")
        return result
    return wrapper


def repeat(n: int) -> Callable:
    """带参数的装饰器：重复执行 n 次。"""
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(*args, **kwargs):
            result = None
            for _ in range(n):
                result = func(*args, **kwargs)
            return result
        return wrapper
    return decorator


@timer
@repeat(3)
def compute_sum(n: int) -> int:
    """计算 1+2+...+n。"""
    return sum(range(n))


print(f"  compute_sum(1000000) = {compute_sum(1000000)}")
print(f"  函数名保留: compute_sum.__name__ = {compute_sum.__name__}")
print(f"  函数文档保留: {compute_sum.__doc__}")


# 类装饰器：用类实现装饰器，可带状态
class CallCounter:
    """统计函数被调用次数。"""
    def __init__(self, func: Callable) -> None:
        self.func = func
        self.count = 0
        wraps(func)(self)   # 复制元信息

    def __call__(self, *args, **kwargs):
        self.count += 1
        print(f"    [CallCounter] 第 {self.count} 次调用 {self.func.__name__}")
        return self.func(*args, **kwargs)


@CallCounter
def greet(name: str) -> str:
    return f"Hello, {name}!"


print(f"  {greet('Alice')}")
print(f"  {greet('Bob')}")
print(f"  总调用次数: {greet.count}")


# ============================================================
# 4. 生成器与迭代器
# ============================================================
section("4. 生成器与迭代器")


def fibonacci(n: int) -> Iterator[int]:
    """生成器：惰性产出前 n 个斐波那契数。"""
    a, b = 0, 1
    for _ in range(n):
        yield a
        a, b = b, a + b


print("  斐波那契前 10 项:", list(fibonacci(10)))

# 生成器表达式：比列表推导省内存
import sys
list_comp = [x ** 2 for x in range(10000)]
gen_expr = (x ** 2 for x in range(10000))
print(f"  列表推导内存 = {sys.getsizeof(list_comp)} bytes")
print(f"  生成器内存   = {sys.getsizeof(gen_expr)} bytes  (远小于列表)")


# 无限生成器 + takewhile
def natural_numbers(start: int = 1) -> Iterator[int]:
    n = start
    while True:
        yield n
        n += 1


from itertools import takewhile
print("  自然数 ≤ 10:", list(takewhile(lambda x: x <= 10, natural_numbers())))


# 用生成器实现数据流（深度学习中的 batch 生成器雏形）
def batch_generator(data: List, batch_size: int) -> Iterator[List]:
    """把数据切成 batch。"""
    for i in range(0, len(data), batch_size):
        yield data[i:i + batch_size]


data = list(range(10))
print(f"  data={data}, batch_size=3:")
for i, batch in enumerate(batch_generator(data, 3)):
    print(f"    batch {i}: {batch}")


# ============================================================
# 5. 类型注解
# ============================================================
section("5. 类型注解")


def split_dataset(
    X: List[List[float]],
    y: List[int],
    test_ratio: float = 0.2,
    seed: Optional[int] = None,
) -> Tuple[List[List[float]], List[List[float]], List[int], List[int]]:
    """切分训练/测试集。返回 (X_train, X_test, y_train, y_test)。

    Parameters
    ----------
    X : 特征矩阵，外层列表是样本，内层是特征
    y : 标签
    test_ratio : 测试集比例
    seed : 随机种子
    """
    import random
    rng = random.Random(seed)
    indices = list(range(len(X)))
    rng.shuffle(indices)
    n_test = int(len(X) * test_ratio)
    test_idx, train_idx = indices[:n_test], indices[n_test:]

    X_train = [X[i] for i in train_idx]
    X_test = [X[i] for i in test_idx]
    y_train = [y[i] for i in train_idx]
    y_test = [y[i] for i in test_idx]
    return X_train, X_test, y_train, y_test


X_dummy = [[float(i), float(i * i)] for i in range(10)]
y_dummy = [i % 2 for i in range(10)]
Xtr, Xte, ytr, yte = split_dataset(X_dummy, y_dummy, test_ratio=0.3, seed=42)
print(f"  训练集大小: {len(Xtr)}, 测试集大小: {len(Xte)}")
print(f"  训练集前 3 个: {Xtr[:3]}")
print(f"  类型注解可读性高，IDE 自动补全和静态检查（mypy）友好")


# 类型注解 + 容器泛型
Vector = List[float]
Matrix = List[Vector]


def matmul(A: Matrix, B: Matrix) -> Matrix:
    """类型注解让矩阵乘法签名一目了然。"""
    rows_A, cols_A = len(A), len(A[0])
    cols_B = len(B[0])
    result = [[0.0] * cols_B for _ in range(rows_A)]
    for i in range(rows_A):
        for j in range(cols_B):
            for k in range(cols_A):
                result[i][j] += A[i][k] * B[k][j]
    return result


A_mat = [[1.0, 2.0], [3.0, 4.0]]
B_mat = [[5.0, 6.0], [7.0, 8.0]]
print(f"  手写矩阵乘法 A@B = {matmul(A_mat, B_mat)}")


# ============================================================
# 6. 上下文管理器与 with 语句
# ============================================================
section("6. 上下文管理器")


class Timer:
    """用 with 语句自动管理资源（计时上下文）。"""
    def __enter__(self) -> "Timer":
        self.start = time.perf_counter()
        print(f"    [Timer] 进入上下文, 计时开始")
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.elapsed = (time.perf_counter() - self.start) * 1000
        print(f"    [Timer] 退出上下文, 耗时 {self.elapsed:.3f} ms")
        # 返回 False 表示不吞掉异常


with Timer() as t:
    total = sum(i * i for i in range(100000))
print(f"  with 块内计算结果: {total}")


# contextlib.contextmanager：用生成器简洁实现上下文管理器
from contextlib import contextmanager


@contextmanager
def open_mock_resource(name: str):
    """模拟资源打开/关闭。"""
    print(f"    [open_mock] 打开资源 {name}")
    resource = {"name": name, "state": "open"}
    try:
        yield resource
    finally:
        resource["state"] = "closed"
        print(f"    [open_mock] 关闭资源 {name}")


with open_mock_resource("model.pt") as r:
    print(f"    使用中: {r}")


# ============================================================
# 7. 综合实战：带日志与缓存的神经网络层（伪实现）
# ============================================================
section("7. 综合实战：装饰器 + dataclass + 类型注解")


@dataclass
class LayerStats:
    """记录层的运行统计。"""
    forward_calls: int = 0
    cache_hits: int = 0


def cached_forward(func: Callable) -> Callable:
    """缓存前向结果（相同输入不重复计算）。"""
    cache: dict = {}

    @wraps(func)
    def wrapper(self, x: tuple):
        if x in cache:
            self.stats.cache_hits += 1
            return cache[x]
        result = func(self, x)
        cache[x] = result
        return result
    return wrapper


class LinearLayer:
    """演示装饰器组合的伪线性层。"""

    def __init__(self, name: str) -> None:
        self.name = name
        self.stats = LayerStats()

    @cached_forward
    def forward(self, x: tuple) -> float:
        """x 用 tuple（可哈希）才能作为缓存 key。"""
        self.stats.forward_calls += 1
        # 假装做了一个耗时计算
        time.sleep(0.01)
        return sum(x) * 0.1


layer = LinearLayer("fc1")
inputs = [(1, 2), (3, 4), (1, 2), (5, 6), (3, 4)]
print(f"  层名: {layer.name}")
for inp in inputs:
    out = layer.forward(inp)
    print(f"    forward{inp} = {out:.2f}")
print(f"  统计: 调用次数={layer.stats.forward_calls}, 缓存命中={layer.stats.cache_hits}")
print(f"  → 5 次调用只算了 3 次，2 次命中缓存（相同输入复用）")

print("\n运行完毕 ✅")
