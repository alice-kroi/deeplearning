import time
import functools
from typing import Callable, Any


def timer(func: Callable) -> Callable:
    @functools.wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        start = time.perf_counter()
        result = func(*args, **kwargs)
        elapsed = time.perf_counter() - start
        print(f"[计时] {func.__name__} 耗时 {elapsed:.4f}s")
        return result
    return wrapper


def retry(max_attempts: int = 3, delay: float = 0.5) -> Callable:
    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            last_exception = None
            for attempt in range(max_attempts):
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    last_exception = e
                    print(f"[重试] {func.__name__} 第 {attempt + 1}/{max_attempts} 次失败: {e}")
                    if attempt < max_attempts - 1:
                        time.sleep(delay)
            raise last_exception
        return wrapper
    return decorator


def log_calls(func: Callable) -> Callable:
    @functools.wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        arg_str = ", ".join([str(a) for a in args] + [f"{k}={v}" for k, v in kwargs.items()])
        print(f"[调用] {func.__name__}({arg_str})")
        result = func(*args, **kwargs)
        print(f"[返回] {func.__name__} → {result}")
        return result
    return wrapper


class Singleton:
    _instance = None

    def __new__(cls, *args: Any, **kwargs: Any) -> "Singleton":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self, value: str = ""):
        if not hasattr(self, '_initialized'):
            self.value = value
            self._initialized = True


def cache(max_size: int = 128) -> Callable:
    def decorator(func: Callable) -> Callable:
        cached: dict = {}

        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            key = (args, tuple(sorted(kwargs.items())))
            if key in cached:
                return cached[key]
            result = func(*args, **kwargs)
            if len(cached) >= max_size:
                cached.pop(next(iter(cached)))
            cached[key] = result
            return result

        wrapper.cache = cached  # type: ignore[attr-defined]
        return wrapper
    return decorator


def test_decorators():
    print("=" * 50)
    print("装饰器演示")
    print("=" * 50)

    @timer
    def slow_compute(n: int) -> int:
        total = 0
        for i in range(n):
            total += i * i
        return total

    print(f"\n1. @timer 计时装饰器")
    result = slow_compute(100000)
    print(f"   结果: {result}")

    @log_calls
    def greet(name: str, excited: bool = False) -> str:
        msg = f"你好, {name}!"
        if excited:
            msg += "！！！"
        return msg

    print(f"\n2. @log_calls 日志装饰器")
    greet("小明")
    greet("小红", excited=True)

    @retry(max_attempts=3, delay=0.1)
    def unstable_network_request(url: str) -> str:
        import random
        if random.random() < 0.5:
            raise ConnectionError(f"无法连接到 {url}")
        return f"来自 {url} 的响应数据"

    print(f"\n3. @retry 重试装饰器")
    for _ in range(3):
        try:
            response = unstable_network_request("https://example.com/api")
            print(f"   成功: {response}")
            break
        except ConnectionError:
            print(f"   最终失败")

    @cache(max_size=2)
    def expensive_compute(x: int) -> int:
        print(f"   [实际计算] expensive_compute({x})")
        return x * x

    print(f"\n4. @cache 缓存装饰器")
    print(f"   第一次调用:")
    expensive_compute(5)
    print(f"   第二次调用 (命中缓存):")
    expensive_compute(5)
    print(f"   新参数 (实际计算):")
    expensive_compute(10)

    print(f"\n5. 类装饰器 - 单例模式")
    s1 = Singleton("第一个")
    s2 = Singleton("第二个")
    print(f"   s1.value = {s1.value}")
    print(f"   s2.value = {s2.value}")
    print(f"   是同一个对象: {s1 is s2}")

    print(f"\n6. 多层装饰器 (从下往上包裹)")

    @timer
    @log_calls
    def pipeline_step(data: str) -> str:
        time.sleep(0.01)
        return data.upper()

    pipeline_step("hello")


if __name__ == "__main__":
    test_decorators()