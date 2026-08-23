from typing import Iterator, List, Dict, Any, Callable, Optional


def fibonacci(n: int) -> Iterator[int]:
    a, b = 0, 1
    for _ in range(n):
        yield a
        a, b = b, a + b


def batch_generator(data: List[Any], batch_size: int) -> Iterator[List[Any]]:
    for i in range(0, len(data), batch_size):
        yield data[i:i + batch_size]


def read_large_csv(path: str, batch_size: int = 1000) -> Iterator[List[Dict[str, Any]]]:
    import csv
    with open(path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        batch = []
        for row in reader:
            batch.append(row)
            if len(batch) >= batch_size:
                yield batch
                batch = []
        if batch:
            yield batch


def range_generator(start: int, stop: int, step: int = 1) -> Iterator[int]:
    current = start
    while current < stop:
        yield current
        current += step


def accumulate() -> Iterator[float]:
    total = 0.0
    while True:
        value = yield total
        if value is None:
            break
        total += value


def test_generators():
    print("=" * 50)
    print("生成器与迭代器演示")
    print("=" * 50)

    print(f"\n1. 斐波那契生成器")
    fib_list = list(fibonacci(10))
    print(f"   fibonacci(10) = {fib_list}")

    print(f"\n2. 批量数据生成器")
    data = list(range(10))
    for batch in batch_generator(data, 3):
        print(f"   批次: {batch}")

    print(f"\n3. range_generator 替代 range")
    print(f"   list(range_generator(0, 10, 2)) = {list(range_generator(0, 10, 2))}")

    print(f"\n4. 列表推导 vs 生成器表达式")
    import sys
    list_comp = [x ** 2 for x in range(10000)]
    gen_expr = (x ** 2 for x in range(10000))
    print(f"   列表推导内存: {sys.getsizeof(list_comp)} bytes")
    print(f"   生成器表达式内存: {sys.getsizeof(gen_expr)} bytes")
    print(f"   生成器节省内存: {sys.getsizeof(list_comp) / sys.getsizeof(gen_expr):.1f}x")

    print(f"\n5. 生成器只能迭代一次")
    gen = (x ** 2 for x in range(5))
    print(f"   第一次: {list(gen)}")
    print(f"   第二次: {list(gen)} (空)")

    print(f"\n6. yield from 委托生成器")

    def sub_gen():
        yield 1
        yield 2

    def main_gen():
        yield from sub_gen()
        yield 3

    print(f"   list(main_gen()) = {list(main_gen())}")

    print(f"\n7. 用生成器处理大数据流 (模拟)")
    print(f"   生成器惰性求值, 不一次性占用内存")
    print(f"   DataLoader 的本质就是复杂的生成器")

    print(f"\n8. itertools 与生成器配合")
    from itertools import islice, chain, count

    numbers = count(1)
    first_5 = list(islice(numbers, 5))
    print(f"   islice(count(1), 5) = {first_5}")

    combined = chain([1, 2], [3, 4], [5])
    print(f"   chain([1,2], [3,4], [5]) = {list(combined)}")


if __name__ == "__main__":
    test_generators()