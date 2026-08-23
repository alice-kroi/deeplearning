from typing import (
    List, Dict, Tuple, Optional, Union, Callable, Any,
    Sequence, Iterable, TypeVar, Generic, Protocol,
    get_type_hints
)


T = TypeVar('T')
K = TypeVar('K')
V = TypeVar('V')


def split_dataset(
    X: List[List[float]],
    y: List[int],
    test_ratio: float = 0.2,
    seed: Optional[int] = None
) -> Tuple[Tuple[List[List[float]], List[int]], Tuple[List[List[float]], List[int]]]:
    import random
    if seed is not None:
        random.seed(seed)
    indices = list(range(len(X)))
    random.shuffle(indices)
    split = int(len(X) * (1 - test_ratio))
    train_idx = indices[:split]
    test_idx = indices[split:]
    return (
        ([X[i] for i in train_idx], [y[i] for i in train_idx]),
        ([X[i] for i in test_idx], [y[i] for i in test_idx])
    )


def create_batches(
    data: Sequence[T],
    batch_size: int
) -> Iterable[List[T]]:
    for i in range(0, len(data), batch_size):
        yield list(data[i:i + batch_size])


class Model(Protocol):
    def fit(self, X: List[List[float]], y: List[int]) -> None: ...
    def predict(self, X: List[List[float]]) -> List[int]: ...
    def score(self, X: List[List[float]], y: List[int]) -> float: ...


class SimpleClassifier:
    def fit(self, X: List[List[float]], y: List[int]) -> None:
        self._mean = sum(x[0] for x in X) / len(X)
        self._classes = list(set(y))

    def predict(self, X: List[List[float]]) -> List[int]:
        return [self._classes[0] if x[0] < self._mean else self._classes[-1] for x in X]

    def score(self, X: List[List[float]], y: List[int]) -> float:
        preds = self.predict(X)
        correct = sum(1 for p, t in zip(preds, y) if p == t)
        return correct / len(y)


def type_hints_demo(
    config: Dict[str, Union[int, float, str]],
    callback: Callable[[str], Optional[int]],
    items: Sequence[T]
) -> Dict[str, Any]:
    result: Dict[str, Any] = {
        'config_keys': list(config.keys()),
        'callback_result': callback('test'),
        'items_count': len(items),
    }
    return result


def test_typing():
    print("=" * 50)
    print("类型注解演示")
    print("=" * 50)

    print(f"\n1. 基本类型注解")
    print(f"   def split_dataset(X, y, test_ratio=0.2) -> ...")
    print(f"   参数和返回值都有类型注解")

    print(f"\n2. 容器类型注解")
    data: List[List[float]] = [[1.0, 2.0], [3.0, 4.0]]
    labels: List[int] = [0, 1]
    print(f"   data: List[List[float]] = {data}")
    print(f"   labels: List[int] = {labels}")

    (train_X, train_y), (test_X, test_y) = split_dataset(data, labels, test_ratio=0.5, seed=42)
    print(f"   训练集: {len(train_X)} 样本")
    print(f"   测试集: {len(test_X)} 样本")

    print(f"\n3. Optional 和 Union")
    value_optional: Optional[int] = None
    value_union: Union[int, str] = "hello"
    print(f"   Optional[int] = {value_optional}")
    print(f"   Union[int, str] = {value_union}")

    print(f"\n4. Callable 回调类型")

    def my_callback(s: str) -> Optional[int]:
        return len(s) if s else None

    result = type_hints_demo(
        config={"lr": 0.01, "epochs": 10, "mode": "train"},
        callback=my_callback,
        items=[1, 2, 3]
    )
    print(f"   type_hints_demo 结果: {result}")

    print(f"\n5. Protocol 鸭子类型接口")
    clf = SimpleClassifier()
    clf.fit(data, labels)
    print(f"   SimpleClassifier.score = {clf.score(data, labels):.4f}")

    print(f"\n6. get_type_hints 查看注解")
    hints = get_type_hints(split_dataset)
    print(f"   split_dataset 参数注解:")
    for name, typ in hints.items():
        print(f"     {name}: {typ}")

    print(f"\n7. Python 3.10+ 新语法")
    print(f"   X | None 替代 Optional[X]")
    print(f"   list[float] 替代 List[float]")
    print(f"   但为兼容性, 课程中仍使用 typing 模块")


if __name__ == "__main__":
    test_typing()