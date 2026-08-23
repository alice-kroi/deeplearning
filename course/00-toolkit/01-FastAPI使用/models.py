from pydantic import BaseModel, Field
from typing import Literal


class ModelInput(BaseModel):
    features: list[float] = Field(..., min_length=4, max_length=4, description="4维特征向量")
    label: Literal["cat", "dog"] = Field(default="cat", description="分类标签")


class ModelOutput(BaseModel):
    prediction: int = Field(..., description="预测类别索引")
    confidence: float = Field(..., description="置信度")
    probabilities: list[float] = Field(..., description="各类别概率")


class BatchModelInput(BaseModel):
    items: list[ModelInput] = Field(..., min_length=1, max_length=32, description="批量输入列表")


class BatchModelOutput(BaseModel):
    results: list[ModelOutput] = Field(..., description="批量预测结果")
    total_time_ms: float = Field(..., description="总耗时（毫秒）")


class HealthResponse(BaseModel):
    status: str = Field(default="ok", description="服务状态")
    model_loaded: bool = Field(default=True, description="模型是否已加载")


class TrainRequest(BaseModel):
    epochs: int = Field(default=10, ge=1, le=100, description="训练轮数")
    learning_rate: float = Field(default=0.01, gt=0, lt=1, description="学习率")


class ErrorResponse(BaseModel):
    detail: str = Field(..., description="错误详情")