import torch
import torch.nn as nn
import time
import os
import sys
from typing import Dict, Any, Callable, List


class CICDPipeline:
    def __init__(self):
        self.stages: List[Dict[str, Any]] = []
        self.results: List[Dict[str, Any]] = []

    def add_stage(self, name: str, fn: Callable, *args, **kwargs):
        self.stages.append({"name": name, "fn": fn, "args": args, "kwargs": kwargs})

    def run(self) -> Dict[str, Any]:
        for stage in self.stages:
            name = stage["name"]
            print(f"▶ 执行阶段: {name}")
            start = time.perf_counter()
            try:
                result = stage["fn"](*stage["args"], **stage["kwargs"])
                elapsed = time.perf_counter() - start
                self.results.append({
                    "name": name, "status": "success",
                    "duration": elapsed, "result": str(result)[:200],
                })
                print(f"  ✓ 完成 ({elapsed:.2f}s)")
            except Exception as e:
                elapsed = time.perf_counter() - start
                self.results.append({
                    "name": name, "status": "failed",
                    "duration": elapsed, "error": str(e),
                })
                print(f"  ✗ 失败: {e}")
                break
        return {"stages": self.results, "success": all(r["status"] == "success" for r in self.results)}


def stage_build():
    torch.manual_seed(42)
    model = nn.Sequential(nn.Linear(10, 32), nn.ReLU(), nn.Linear(32, 3))
    return model


def stage_test(model):
    x = torch.randn(100, 10)
    y = torch.randint(0, 3, (100,))
    logits = model(x)
    loss = nn.CrossEntropyLoss()(logits, y)
    acc = (logits.argmax(dim=1) == y).float().mean().item()
    return {"loss": loss.item(), "accuracy": acc}


def stage_package(model, path):
    torch.save(model.state_dict(), path)
    return f"已保存到 {path}"


def stage_deploy(path):
    return f"从 {path} 加载模型并部署到生产环境"


def run_pipeline_demo():
    print("=" * 60)
    print("CI/CD 流水线演示")
    print("=" * 60)

    pipeline = CICDPipeline()
    model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model_artifact.pt")

    pipeline.add_stage("构建", stage_build)
    pipeline.add_stage("测试", stage_test, None)
    pipeline.add_stage("打包", stage_package, None, model_path)
    pipeline.add_stage("部署", stage_deploy, model_path)

    print("\n运行流水线...")
    for stage_def in pipeline.stages:
        if stage_def["name"] == "测试":
            model = stage_build()
            stage_def["args"] = (model,)
        elif stage_def["name"] == "打包":
            model = stage_build()
            stage_def["args"] = (model,)

    result = pipeline.run()
    print(f"\n流水线状态: {'成功' if result['success'] else '失败'}")
    for r in result["stages"]:
        status = "✓" if r["status"] == "success" else "✗"
        print(f"  {status} {r['name']} ({r['duration']:.2f}s)")


if __name__ == "__main__":
    run_pipeline_demo()