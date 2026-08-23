import torch
import torch.nn as nn
import time
import threading
from collections import deque
from typing import Dict, Any, Optional


class ModelServer:
    def __init__(self, model: nn.Module, max_batch_size: int = 32, timeout_ms: int = 50):
        self.model = model
        self.max_batch_size = max_batch_size
        self.timeout_ms = timeout_ms
        self.request_queue: deque = deque()
        self.lock = threading.Lock()
        self.running = False
        self._stats = {"total_requests": 0, "total_batches": 0}

    def start(self):
        self.running = True
        thread = threading.Thread(target=self._batch_process_loop, daemon=True)
        thread.start()

    def stop(self):
        self.running = False

    def _batch_process_loop(self):
        while self.running:
            time.sleep(0.001)
            with self.lock:
                if len(self.request_queue) == 0:
                    continue
                batch = list(self.request_queue)
                self.request_queue.clear()
            if len(batch) > 0:
                self._process_batch(batch)

    def _process_batch(self, batch):
        inputs = [item["input"] for item in batch]
        futures = [item["future"] for item in batch]
        x = torch.tensor(inputs, dtype=torch.float32)
        with torch.no_grad():
            logits = self.model(x)
            probs = torch.softmax(logits, dim=-1)
            preds = probs.argmax(dim=-1)
        for i, future in enumerate(futures):
            future["result"] = {
                "prediction": preds[i].item(),
                "probability": probs[i, preds[i]].item(),
            }
            future["done"] = True
        self._stats["total_batches"] += 1
        self._stats["total_requests"] += len(batch)

    def predict(self, features: list[float]) -> Dict[str, Any]:
        future = {"done": False, "result": None}
        with self.lock:
            self.request_queue.append({"input": features, "future": future})
        start = time.perf_counter()
        while not future["done"]:
            if time.perf_counter() - start > self.timeout_ms / 1000:
                return {"error": "timeout", "prediction": -1}
            time.sleep(0.001)
        return future["result"]

    def get_stats(self) -> Dict[str, Any]:
        return self._stats


def run_model_server_demo():
    print("=" * 60)
    print("模型服务化演示")
    print("=" * 60)

    class SimpleModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(10, 32), nn.ReLU(), nn.Linear(32, 3)
            )

        def forward(self, x):
            return self.net(x)

    model = SimpleModel()
    model.eval()

    server = ModelServer(model, max_batch_size=16, timeout_ms=200)
    server.start()
    print("模型服务器已启动")

    print("\n发送单样本请求...")
    result = server.predict([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    print(f"  结果: {result}")

    print("\n并发发送 10 个请求...")
    import concurrent.futures
    def send_req(i):
        return server.predict([float(i) / 10] * 10)

    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
        futures = [executor.submit(send_req, i) for i in range(10)]
        results = [f.result() for f in futures]
    print(f"  完成 {len(results)} 个请求")

    stats = server.get_stats()
    print(f"\n服务器统计: {stats}")

    server.stop()
    print("\n核心概念：")
    print("  1. 批处理推理：将多个请求打包成 batch 一次推理")
    print("  2. 异步队列：请求排队等待，减少 GPU 空闲")
    print("  3. 超时机制：防止单个请求阻塞整个服务")


if __name__ == "__main__":
    run_model_server_demo()