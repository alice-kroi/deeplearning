import torch
import torch.nn as nn
import torch.optim as optim
import time


class MLP(nn.Module):
    def __init__(self, in_dim: int = 4, hidden_dim: int = 16, num_classes: int = 3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


_model_singleton: MLP | None = None


def get_model() -> MLP:
    global _model_singleton
    if _model_singleton is None:
        _model_singleton = MLP(in_dim=4, num_classes=3)
        _model_singleton.eval()
    return _model_singleton


def set_model(model: MLP) -> None:
    global _model_singleton
    _model_singleton = model
    model.eval()


def generate_synthetic_data(n_samples: int = 200):
    torch.manual_seed(42)
    X = torch.randn(n_samples, 4)
    w_true = torch.randn(4, 3)
    y = torch.argmax(X @ w_true + 0.1 * torch.randn(n_samples, 3), dim=1)
    return X, y


def train_model(epochs: int = 10, lr: float = 0.01) -> dict:
    model = MLP(in_dim=4, num_classes=3)
    model.train()
    X, y = generate_synthetic_data()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9)

    losses = []
    start_time = time.time()
    for epoch in range(epochs):
        optimizer.zero_grad()
        logits = model(X)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())

    model.eval()
    set_model(model)

    with torch.no_grad():
        logits = model(X)
        preds = torch.argmax(logits, dim=1)
        acc = (preds == y).float().mean().item()

    elapsed = (time.time() - start_time) * 1000
    return {
        "epochs": epochs,
        "final_loss": losses[-1],
        "accuracy": acc,
        "training_time_ms": elapsed,
    }


def predict_single(features: list[float], model: MLP) -> dict:
    x = torch.tensor([features], dtype=torch.float32)
    with torch.no_grad():
        logits = model(x)
        prob = torch.softmax(logits, dim=-1)
        conf, pred = prob.max(dim=-1)
    return {
        "prediction": int(pred.item()),
        "confidence": float(conf.item()),
        "probabilities": prob.squeeze(0).tolist(),
    }


def predict_batch(items: list[dict], model: MLP) -> tuple[list[dict], float]:
    start_time = time.time()
    results = []
    with torch.no_grad():
        for item in items:
            features = item["features"]
            x = torch.tensor([features], dtype=torch.float32)
            logits = model(x)
            prob = torch.softmax(logits, dim=-1)
            conf, pred = prob.max(dim=-1)
            results.append({
                "prediction": int(pred.item()),
                "confidence": float(conf.item()),
                "probabilities": prob.squeeze(0).tolist(),
            })
    elapsed = (time.time() - start_time) * 1000
    return results, elapsed


def write_log(msg: str) -> None:
    with open("app.log", "a", encoding="utf-8") as f:
        f.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}\n")