from fastapi import APIRouter, Depends, BackgroundTasks, HTTPException
from fastapi.responses import StreamingResponse
from models import (
    ModelInput, ModelOutput,
    BatchModelInput, BatchModelOutput,
    HealthResponse, TrainRequest, ErrorResponse,
)
from services import get_model, predict_single, predict_batch, train_model, write_log, set_model, MLP
import time

router = APIRouter()


@router.get("/health", response_model=HealthResponse, summary="健康检查")
def health_check(model: MLP = Depends(get_model)) -> HealthResponse:
    return HealthResponse(status="ok", model_loaded=model is not None)


@router.get("/items/{item_id}", summary="获取物品信息")
def read_item(item_id: int, q: str | None = None) -> dict:
    if item_id < 0:
        raise HTTPException(status_code=404, detail="物品不存在")
    return {"item_id": item_id, "q": q}


@router.post("/predict", response_model=ModelOutput, summary="单条推理")
def predict(inp: ModelInput, model: MLP = Depends(get_model)) -> ModelOutput:
    result = predict_single(inp.features, model)
    return ModelOutput(**result)


@router.post("/batch_predict", response_model=BatchModelOutput, summary="批量推理")
def batch_predict(inp: BatchModelInput, model: MLP = Depends(get_model)) -> BatchModelOutput:
    items = [item.model_dump() for item in inp.items]
    results, elapsed = predict_batch(items, model)
    return BatchModelOutput(results=[ModelOutput(**r) for r in results], total_time_ms=elapsed)


@router.post("/train", summary="训练模型（后台任务）")
def train(req: TrainRequest, bg: BackgroundTasks) -> dict:
    bg.add_task(write_log, f"训练任务已启动: epochs={req.epochs}, lr={req.learning_rate}")

    def _do_train():
        result = train_model(epochs=req.epochs, lr=req.learning_rate)
        write_log(f"训练完成: accuracy={result['accuracy']:.4f}, loss={result['final_loss']:.4f}")
        return result

    result = _do_train()
    return {"status": "completed", "result": result}


@router.get("/stream", summary="流式响应演示")
def stream_numbers(start: int = 1, end: int = 100, delay: float = 0.05):
    def generate():
        for i in range(start, end + 1):
            yield f"{i}\n"
            time.sleep(delay)
    return StreamingResponse(generate(), media_type="text/plain")


@router.post("/items", response_model=dict, summary="创建物品")
def create_item(item: dict) -> dict:
    if not item.get("name"):
        raise HTTPException(status_code=400, detail="名称不能为空")
    item_id = hash(item["name"]) % 100000
    return {"id": item_id, **item}