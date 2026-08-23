import torch
import torch.nn as nn
import math


def symmetric_quantize_int8(tensor: torch.Tensor):
    abs_max = tensor.abs().max()
    if abs_max == 0:
        return torch.zeros_like(tensor, dtype=torch.int8), 1.0
    scale = abs_max / 127.0
    q = torch.round(tensor / scale).clamp(-127, 127).to(torch.int8)
    return q, scale.item()


def asymmetric_quantize_uint8(tensor: torch.Tensor):
    t_min, t_max = tensor.min(), tensor.max()
    if t_max == t_min:
        return torch.zeros_like(tensor, dtype=torch.uint8), 1.0, 0
    scale = (t_max - t_min) / 255.0
    zero_point = int(-t_min / scale)
    q = torch.round(tensor / scale + zero_point).clamp(0, 255).to(torch.uint8)
    return q, scale.item(), zero_point


def dequantize(q: torch.Tensor, scale: float, zero_point: int = 0) -> torch.Tensor:
    return (q.to(torch.float32) - zero_point) * scale


def per_channel_quantize(weight: torch.Tensor):
    out_channels = weight.shape[0]
    q_weight = torch.zeros(out_channels, *weight.shape[1:], dtype=torch.int8)
    scales = torch.zeros(out_channels)
    for c in range(out_channels):
        w = weight[c]
        abs_max = w.abs().max()
        scale = abs_max / 127.0 if abs_max > 0 else 1.0
        q_weight[c] = torch.round(w / scale).clamp(-127, 127).to(torch.int8)
        scales[c] = scale
    return q_weight, scales


def measure_model_size(model: nn.Module):
    total_params = sum(p.numel() for p in model.parameters())
    fp32_size = total_params * 4
    int8_size = total_params * 1
    return {
        "参数数量": total_params,
        "FP32 大小 (字节)": fp32_size,
        "INT8 大小 (字节)": int8_size,
        "压缩比": f"{fp32_size / int8_size:.1f}x",
    }


def quantize_model_ptq(model: nn.Module, calibration_loader=None):
    model.eval()
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            w = module.weight.data
            q_w, scale = symmetric_quantize_int8(w)
            module.weight.data = dequantize(q_w, scale)
            setattr(module, "_quant_scale", scale)
    return model


class QuantizedLinear(nn.Module):
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        q_weight = torch.zeros(out_features, in_features, dtype=torch.int8)
        scale = torch.zeros(out_features)
        self.register_buffer("q_weight", q_weight)
        self.register_buffer("scale", scale)
        self.register_buffer("bias", torch.zeros(out_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.q_weight.to(torch.float32) * self.scale.unsqueeze(1)
        return x @ w.t() + self.bias


def convert_to_quantized_model(model: nn.Module) -> nn.Module:
    model.eval()
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            q_linear = QuantizedLinear(module.in_features, module.out_features)
            with torch.no_grad():
                q_w, s = per_channel_quantize(module.weight.data)
                q_linear.q_weight.copy_(q_w)
                q_linear.scale.copy_(s)
                q_linear.bias.copy_(module.bias.data if module.bias else torch.zeros(module.out_features))
            parent_name = ".".join(name.split(".")[:-1])
            attr_name = name.split(".")[-1]
            parent = model
            for part in parent_name.split("."):
                if part:
                    parent = getattr(parent, part)
            setattr(parent, attr_name, q_linear)
    return model