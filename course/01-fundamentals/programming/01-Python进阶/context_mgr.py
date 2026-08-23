import time
from contextlib import contextmanager
from typing import Any, Generator, IO, Optional


class Timer:
    def __init__(self, name: str = "") -> None:
        self.name = name
        self.elapsed: float = 0.0

    def __enter__(self) -> "Timer":
        self.start = time.perf_counter()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.elapsed = time.perf_counter() - self.start
        label = f"[{self.name}] " if self.name else ""
        print(f"{label}耗时: {self.elapsed:.4f}s")


@contextmanager
def temporary_directory(path: str) -> Generator[str, None, None]:
    import os
    import shutil
    os.makedirs(path, exist_ok=True)
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


@contextmanager
def suppressed_output() -> Generator[None, None, None]:
    import io
    import sys
    old_stdout = sys.stdout
    old_stderr = sys.stderr
    sys.stdout = io.StringIO()
    sys.stderr = io.StringIO()
    try:
        yield
    finally:
        sys.stdout = old_stdout
        sys.stderr = old_stderr


class DatabaseConnection:
    def __init__(self, host: str, port: int = 5432) -> None:
        self.host = host
        self.port = port
        self.connected = False

    def __enter__(self) -> "DatabaseConnection":
        self.connected = True
        print(f"连接到数据库 {self.host}:{self.port}")
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.connected = False
        if exc_type:
            print(f"发生错误: {exc_val}")
        print(f"断开数据库连接")

    def query(self, sql: str) -> list:
        if not self.connected:
            raise RuntimeError("未连接到数据库")
        print(f"执行查询: {sql}")
        return []


@contextmanager
def experiment_tracker(name: str) -> Generator[dict, None, None]:
    print(f"开始实验: {name}")
    logs: dict = {"name": name, "steps": []}
    try:
        yield logs
    finally:
        print(f"结束实验: {name}, 共 {len(logs['steps'])} 步")


class IndentationManager:
    def __init__(self, indent_str: str = "  ") -> None:
        self.indent_str = indent_str
        self.level = 0

    def __enter__(self) -> "IndentationManager":
        self.level += 1
        return self

    def __exit__(self, *args: Any) -> None:
        self.level -= 1

    def print(self, msg: str) -> None:
        print(f"{self.indent_str * self.level}{msg}")


def test_context_managers():
    print("=" * 50)
    print("上下文管理器演示")
    print("=" * 50)

    print(f"\n1. Timer 类 - 计时器上下文")
    with Timer("数据加载") as t:
        data = list(range(100000))
        _ = [x ** 2 for x in data]
    print(f"   t.elapsed = {t.elapsed:.4f}s")

    print(f"\n2. @contextmanager 装饰器 - 临时目录")
    import os
    with temporary_directory("/tmp/test_dir") as tmpdir:
        print(f"   在临时目录中: {tmpdir}")
        print(f"   目录存在: {os.path.exists(tmpdir)}")
    print(f"   退出后目录已清理: {not os.path.exists('/tmp/test_dir')}")

    print(f"\n3. 数据库连接 (类方式)")
    try:
        with DatabaseConnection("localhost") as db:
            db.query("SELECT * FROM users")
    except Exception as e:
        print(f"   错误: {e}")

    print(f"\n4. 实验追踪器")
    with experiment_tracker("超参搜索") as logs:
        logs["steps"].append("尝试 lr=0.01")
        logs["steps"].append("尝试 lr=0.001")
        logs["steps"].append("选择最佳模型")

    print(f"\n5. 抑制输出")
    with suppressed_output():
        print("这段输出被抑制了")
    print(f"   输出恢复正常")

    print(f"\n6. 缩进管理器")
    im = IndentationManager()
    with im:
        im.print("第一层")
        with im:
            im.print("第二层")
            with im:
                im.print("第三层")
        im.print("回到第一层")

    print(f"\n上下文管理器的核心价值:")
    print(f"   保证资源释放, 即使发生异常")
    print(f"   with 语句 = try-finally 的语法糖")


if __name__ == "__main__":
    test_context_managers()