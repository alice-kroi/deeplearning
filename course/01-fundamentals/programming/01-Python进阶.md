---
title: "Python 进阶"
module: "programming"
stage: "fundamentals"
difficulty: "进阶"
duration: "3小时"
prerequisites: ["Python 基本语法", "函数与模块基础"]
learning_objectives:
  - "掌握面向对象编程（类、继承、多态、特殊方法）"
  - "理解并能编写函数装饰器与带参数的装饰器"
  - "掌握生成器与迭代器，理解惰性求值"
  - "熟练使用类型注解提升代码可维护性"
status: "未开始"
created_at: "2026-08-08"
---

# Python 进阶

> 难度：进阶 | 时长：3小时 | 状态：未开始

## 学习目标

完成本课程后，你将能够：
1. 用类与继承组织复杂代码，正确实现 `__init__`、`__repr__` 等特殊方法
2. 编写函数装饰器和带参数装饰器，实现横切逻辑（日志、计时、缓存）
3. 用生成器处理大数据流，避免一次性载入内存
4. 使用 `typing` 模块为函数添加类型注解，配合 IDE 与 mypy 静态检查

## 前置知识

- Python 基本语法（变量、循环、函数、列表/字典）
- 了解 `import` 与模块
- 基本的命令行运行 Python 脚本经验

---

## 一、概念讲解

Python 是深度学习生态的"通用语言"。掌握进阶特性，能让你写出更简洁、可维护、可复用的代码——这是阅读 PyTorch/Transformers 源码的前提。

### 1.1 面向对象 (OOP)

- **类 (Class)**：把数据（属性）和行为（方法）打包在一起。
- **继承 (Inheritance)**：子类复用父类的代码，并扩展或覆盖行为。
- **多态 (Polymorphism)**：同一接口，不同子类有不同实现。
- **特殊方法 (Dunder methods)**：`__init__`、`__repr__`、`__eq__`、`__len__` 等让自定义类像内置类型一样工作。

深度学习中，模型本身就是一个类（继承 `nn.Module`），数据集是类（继承 `Dataset`），所以 OOP 是必备技能。

### 1.2 dataclass

`@dataclass` 装饰器自动生成 `__init__`/`__repr__`/`__eq__`，非常适合"纯数据容器"——比如训练配置、超参数、样本结构。

```python
from dataclasses import dataclass, field

@dataclass
class TrainConfig:
    lr: float = 1e-3
    batch_size: int = 32
    tags: list = field(default_factory=list)   # 可变默认值必须用 default_factory
```

### 1.3 装饰器

装饰器是"接受函数返回函数"的高阶函数，用于在不修改原函数的前提下增加行为（日志、计时、缓存、权限校验）。深度学习中 `@torch.no_grad()`、`@property`、`@staticmethod` 都是装饰器。

```python
def timer(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        result = func(*args, **kwargs)
        print(f"{func.__name__} 耗时 {time.perf_counter()-start:.3f}s")
        return result
    return wrapper

@timer
def train_one_epoch(): ...
```

### 1.4 生成器与迭代器

生成器用 `yield` 惰性产出值，**不一次性占用内存**。处理大数据集（图像、文本流）时几乎是唯一可行的方式。

```python
def batch_generator(data, batch_size):
    for i in range(0, len(data), batch_size):
        yield data[i:i+batch_size]
```

`DataLoader` 的本质就是一个复杂的生成器。

### 1.5 类型注解

类型注解不强制运行时行为，但提供：
- 更好的可读性（签名即文档）
- IDE 自动补全与跳转
- mypy/pyright 静态检查，提前发现 bug

```python
from typing import List, Optional, Tuple

def split_dataset(X: List[List[float]], test_ratio: float = 0.2) -> Tuple[List, List]:
    ...
```

Python 3.9+ 可直接用 `list[float]`，3.10+ 支持 `X | None` 替代 `Optional[X]`。

---

## 二、数学原理

> 本节为编程主题，无数学公式。但类型注解可视为一种"轻量级的形式化规约"——它声明了函数的**契约**（输入输出类型），类似数学中函数的定义域与值域。

类型系统的层级关系：

```
Any                          ← 顶层类型，无约束
  ├─ int  (subtype of float 在类型检查器中)
  ├─ float
  ├─ str
  ├─ list[T]                 ← 泛型容器
  ├─ Optional[T] = T | None  ← 可空类型
  └─ ...
None                         ← 底层类型（NoneType）
```

协变 (covariance)：`List[Dog]` 不是 `List[Animal]` 的子类型（列表可写），但 `Sequence[Dog]` 是 `Sequence[Animal]` 的子类型（只读）——这是初学者常踩的类型陷阱。

---

## 三、代码实现

完整可运行代码见同目录下 [`01-Python进阶.py`](./01-Python进阶.py)。关键片段：

**面向对象与多态**：

```python
class Animal:
    def __init__(self, name: str, age: int) -> None:
        self.name = name
        self.age = age
    def speak(self) -> str:
        raise NotImplementedError("子类必须实现 speak")
    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name={self.name!r}, age={self.age})"

class Dog(Animal):
    def __init__(self, name, age, breed):
        super().__init__(name, age)        # 调用父类构造器
        self.breed = breed
    def speak(self) -> str:
        return f"{self.name} 汪汪叫 🐕"
```

**带参数的装饰器**：

```python
def repeat(n: int) -> Callable:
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
    return sum(range(n))
```

**生成器 + itertools**：

```python
def batch_generator(data: List, batch_size: int) -> Iterator[List]:
    for i in range(0, len(data), batch_size):
        yield data[i:i + batch_size]

# 列表推导 vs 生成器：内存对比
list_comp = [x ** 2 for x in range(10000)]   # 一次创建所有
gen_expr  = (x ** 2 for x in range(10000))   # 惰性，几乎不占内存
```

**上下文管理器**：

```python
class Timer:
    def __enter__(self) -> "Timer":
        self.start = time.perf_counter()
        return self
    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.elapsed = (time.perf_counter() - self.start) * 1000

with Timer() as t:
    total = sum(i * i for i in range(100000))
```

**代码讲解**：
- `@wraps(func)` 必须加，否则被装饰函数的 `__name__`/`__doc__` 会被覆盖为 `wrapper`，影响调试与文档生成
- `default_factory=list` 是 dataclass 中处理可变默认值的正确方式，直接写 `tags: list = []` 会所有实例共享同一个列表
- `__enter__` 返回 `self`，让 `with Timer() as t:` 中的 `t` 可用
- 类型注解在 Python 3.10+ 推荐用 `X | None` 代替 `Optional[X]`，更简洁

---

## 四、可视化说明

**装饰器的"洋葱"结构**（多层装饰器从下往上包）：

```
@timer          ← 最外层
@repeat(3)      ← 中间层
def compute_sum(n): ...   ← 原函数（最内层）

调用 compute_sum(n) 时执行顺序：
   timer 进入 → repeat 进入 → 原函数执行(×3) → repeat 退出 → timer 退出打印耗时

       ┌────── timer ──────┐
       │  ┌── repeat(3) ─┐ │
       │  │   原函数()   │ │
       │  └──────────────┘ │
       └───────────────────┘
```

**生成器的惰性求值**：

```
   调用 fibonacci(10)
        │
        ▼  返回 generator 对象（不立即计算）
   ┌────────────────────────────────┐
   │ next() → 0 │ 1 │ 1 │ 2 │ ... │ 34 │ StopIteration
   └────────────────────────────────┘
   每次只产出一个值，用完即弃 → 省内存
```

**上下文管理器生命周期**：

```
   with Timer() as t:
        │
   ┌────┴─────┐
   │ __enter__│ → 返回 t, 计时开始
   └────┬─────┘
        │  ── 用户代码块 ──
        │  （即使抛异常也会走到 __exit__）
   ┌────┴─────┐
   │ __exit__ │ → 计时结束, 清理资源
   └──────────┘
```

---

## 五、常见问题与陷阱

1. **可变默认参数**：`def f(items=[])` 中所有调用共享同一个列表。应改用 `None` 哨兵或 `field(default_factory=list)`。
2. **忘记 `super().__init__()`**：子类不调用父类构造器，父类属性就不会被初始化。
3. **装饰器忘加 `@wraps`**：导致函数名变成 `wrapper`，docstring 丢失，调试困难。
4. **生成器只能迭代一次**：`gen = (x for x in range(10))`，遍历完后再次遍历是空的。需要多次遍历请用 `list(gen)` 或定义生成器函数重新调用。
5. **类型注解的"假安全"**：注解不强制运行时类型，仍需 mypy 静态检查才能发现 bug。`Optional[X]` 不等于"必填"，需配合默认值 `= None`。
6. **在生成器中混用 `return value`**：生成器中 `return` 只能终止迭代，`return value` 会把 `value` 放进 `StopIteration.value`，普通 `for` 循环拿不到，需用 `.send()` 协程模式。

---

## 六、实践练习

完成以下练习巩固所学内容：

1. **实现 `@retry(n)` 装饰器**（🟢入门）：被装饰函数抛异常时自动重试最多 $n$ 次，全部失败才抛出。在模拟网络请求函数上测试。
2. **流式读取大文件**（🟡进阶）：写一个生成器 `read_large_csv(path, batch_size=1000)`，每次 `yield` 一批行；用一个 10 万行的假数据验证内存占用恒定。
3. **类型化 ML Pipeline**（🔴高级）：用 `dataclass` 定义 `Dataset`/`Model`/`Trainer` 三个类，加上完整类型注解；用 `@contextmanager` 实现 `experiment_tracker` 上下文管理器记录训练日志；用 mypy 检查全部代码无类型错误。

---

## 七、小结

本节核心要点：
- **OOP** 用类与继承组织代码，特殊方法让自定义类型像内置类型一样自然
- **`@dataclass`** 是写配置/数据容器的首选，自动生成样板代码
- **装饰器** = 函数变换函数，`@wraps` 不可少，多层装饰器从下往上"洋葱式"包裹
- **生成器** `yield` 惰性产出，处理大数据流必备，`DataLoader` 的本质
- **类型注解** 是"轻量级契约"，配合 mypy/IDE 大幅提升可维护性
- **上下文管理器** 用 `with` 保证资源释放，`__enter__`/`__exit__` 或 `@contextmanager`

---

## 八、扩展阅读

- 📖 **书籍**：《Fluent Python》(Ramalho) 第 1、7、9、11 章 —— Python 进阶圣经
- 📖 **书籍**：《Effective Python》(Slatkin) —— 90 条最佳实践
- 🔗 **文档**：[Python typing 模块](https://docs.python.org/3/library/typing.html) - 类型注解完整参考
- 🔗 **工具**：[mypy](https://mypy-lang.org/) - 静态类型检查器
- ➡️ **下一节**：[NumPy 与 Pandas](./02-NumPy与Pandas.md)
