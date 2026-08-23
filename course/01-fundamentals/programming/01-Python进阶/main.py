import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from oop import test_oop
from decorators import test_decorators
from generators import test_generators
from typing_demo import test_typing
from context_mgr import test_context_managers


def main():
    print("=" * 60)
    print("Python 进阶 - 课程代码演示")
    print("=" * 60)

    test_oop()
    print()
    test_decorators()
    print()
    test_generators()
    print()
    test_typing()
    print()
    test_context_managers()

    print("\n" + "=" * 60)
    print("课程要点总结:")
    print("=" * 60)
    print("1. OOP 用类与继承组织代码, 特殊方法让自定义类型像内置类型")
    print("2. @dataclass 是写配置/数据容器的首选")
    print("3. 装饰器 = 函数变换函数, @wraps 不可少")
    print("4. 生成器 yield 惰性产出, 处理大数据流必备")
    print("5. 类型注解是轻量级契约, 配合 mypy/IDE 提升可维护性")
    print("6. 上下文管理器用 with 保证资源释放")


if __name__ == "__main__":
    main()