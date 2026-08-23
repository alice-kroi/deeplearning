from fastapi import FastAPI
from pydantic import BaseModel
import torch
import torch.nn as nn


class PredictRequest(BaseModel):
    features: list[float]


class PredictResponse(BaseModel):
    prediction: int
    probability: float
    confidence: float


class ModelServer(nn.Module):
    def __init__(self, input_dim: int = 10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 3),
        )

    def forward(self, x):
        return self.net(x)


model = ModelServer()
model.eval()


def create_app() -> FastAPI:
    app = FastAPI(title="模型推理服务", version="1.0.0")

    @app.get("/health")
    def health_check():
        return {"status": "healthy", "model": "mlp", "device": "cpu"}

    @app.post("/predict", response_model=PredictResponse)
    def predict(req: PredictRequest):
        x = torch.tensor([req.features], dtype=torch.float32)
        with torch.no_grad():
            logits = model(x)
            probs = torch.softmax(logits, dim=-1)
            pred = probs.argmax(dim=-1).item()
            confidence = probs.max(dim=-1).values.item()
        return PredictResponse(
            prediction=pred,
            probability=probs[0, pred].item(),
            confidence=confidence,
        )

    @app.get("/info")
    def model_info():
        total_params = sum(p.numel() for p in model.parameters())
        return {
            "architecture": "MLP",
            "parameters": total_params,
            "input_dim": 10,
            "output_dim": 3,
        }

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn
    print("启动模型服务...")
    print("访问 http://127.0.0.1:8000/docs 查看 API 文档")
    uvicorn.run(app, host="127.0.0.1", port=8000)