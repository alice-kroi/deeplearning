from fastapi import APIRouter
from pydantic import BaseModel
import torch
import torch.nn as nn


router = APIRouter(prefix="/api/v1", tags=["predict"])


class PredictRequest(BaseModel):
    features: list[float]


class BatchPredictRequest(BaseModel):
    features_list: list[list[float]]


class PredictResponse(BaseModel):
    prediction: int
    probability: float


class BatchPredictResponse(BaseModel):
    predictions: list[int]
    probabilities: list[float]


class ClassifierModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(10, 32),
            nn.ReLU(),
            nn.Linear(32, 3),
        )

    def forward(self, x):
        return self.net(x)


model = ClassifierModel()
model.eval()


@router.post("/predict", response_model=PredictResponse, summary="单样本预测")
async def predict_single(req: PredictRequest):
    x = torch.tensor([req.features], dtype=torch.float32)
    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=-1)
        pred = probs.argmax(dim=-1).item()
    return PredictResponse(prediction=pred, probability=probs[0, pred].item())


@router.post("/predict/batch", response_model=BatchPredictResponse, summary="批量预测")
async def predict_batch(req: BatchPredictRequest):
    x = torch.tensor(req.features_list, dtype=torch.float32)
    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=-1)
        preds = probs.argmax(dim=-1).tolist()
        probs_list = probs.max(dim=-1).values.tolist()
    return BatchPredictResponse(predictions=preds, probabilities=probs_list)


@router.get("/model/info", summary="获取模型信息")
async def get_model_info():
    total = sum(p.numel() for p in model.parameters())
    return {"name": "Classifier", "parameters": total, "classes": 3}