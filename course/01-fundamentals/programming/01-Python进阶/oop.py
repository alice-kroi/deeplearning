from dataclasses import dataclass, field
from typing import List, Optional


class Animal:
    def __init__(self, name: str, age: int) -> None:
        self.name = name
        self.age = age

    def speak(self) -> str:
        raise NotImplementedError("子类必须实现 speak 方法")

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name={self.name!r}, age={self.age})"

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Animal):
            return NotImplemented
        return self.name == other.name and self.age == other.age

    def __len__(self) -> int:
        return len(self.name)


class Dog(Animal):
    def __init__(self, name: str, age: int, breed: str) -> None:
        super().__init__(name, age)
        self.breed = breed

    def speak(self) -> str:
        return f"{self.name} 汪汪叫！🐕"

    def fetch(self, item: str) -> str:
        return f"{self.name} 去捡 {item}！"

    def __repr__(self) -> str:
        return f"Dog(name={self.name!r}, age={self.age}, breed={self.breed!r})"


class Cat(Animal):
    def __init__(self, name: str, age: int, indoor: bool = True) -> None:
        super().__init__(name, age)
        self.indoor = indoor

    def speak(self) -> str:
        return f"{self.name} 喵喵叫！🐈"

    def __repr__(self) -> str:
        return f"Cat(name={self.name!r}, age={self.age}, indoor={self.indoor})"


@dataclass
class TrainConfig:
    lr: float = 1e-3
    batch_size: int = 32
    epochs: int = 10
    tags: List[str] = field(default_factory=list)
    description: Optional[str] = None


@dataclass
class DatasetInfo:
    name: str
    num_samples: int
    num_features: int
    num_classes: int = 2


def test_oop():
    print("=" * 50)
    print("面向对象编程演示")
    print("=" * 50)

    dog = Dog("旺财", 3, "柴犬")
    cat = Cat("咪咪", 2, indoor=True)

    print(f"\n1. 类的创建与特殊方法")
    print(f"   Dog: {dog}")
    print(f"   Cat: {cat}")
    print(f"   len(dog) = {len(dog)}")
    print(f"   dog.speak() = {dog.speak()}")
    print(f"   dog.fetch('球') = {dog.fetch('球')}")

    print(f"\n2. 继承与多态")
    animals = [dog, cat]
    for animal in animals:
        print(f"   {animal.__class__.__name__}.speak() = {animal.speak()}")

    print(f"\n3. 方法解析顺序 (MRO)")
    print(f"   Dog MRO: {[c.__name__ for c in Dog.__mro__]}")

    print(f"\n4. dataclass 自动生成代码")
    config = TrainConfig(lr=0.01, batch_size=64, epochs=5)
    print(f"   TrainConfig: {config}")
    dataset = DatasetInfo("cifar10", 50000, 3072, 10)
    print(f"   DatasetInfo: {dataset}")

    print(f"\n5. field(default_factory=list) 避免可变默认值陷阱")
    config2 = TrainConfig(tags=["baseline"])
    config3 = TrainConfig(tags=["experiment"])
    print(f"   config2.tags: {config2.tags}")
    print(f"   config3.tags: {config3.tags}")
    print(f"   两者独立: {config2.tags is not config3.tags}")

    print(f"\n6. 类方法与静态方法")

    class Counter:
        count = 0

        def __init__(self):
            Counter.count += 1

        @classmethod
        def from_string(cls, s: str) -> "Counter":
            return cls()

        @staticmethod
        def get_count() -> int:
            return Counter.count

    c1 = Counter()
    c2 = Counter()
    print(f"   Counter.count = {Counter.get_count()}")


if __name__ == "__main__":
    test_oop()