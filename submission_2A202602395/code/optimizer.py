"""Bộ tối ưu, lịch tốc độ học và chuẩn gradient trước khi cắt."""
from __future__ import annotations
import math
import torch

OPTIMIZERS = ("sgd", "sgd_momentum", "adam", "adamw")


def build_optimizer(name, params, lr, weight_decay=0.0, momentum=0.9,
                    betas=(0.9, 0.999), eps=1e-8):
    if name not in OPTIMIZERS or lr is None or lr <= 0:
        raise ValueError("Tên bộ tối ưu hoặc tốc độ học không hợp lệ")
    if name in ("sgd", "sgd_momentum"):
        return torch.optim.SGD(params, lr=lr, weight_decay=weight_decay,
                               momentum=momentum if name == "sgd_momentum" else 0)
    cls = torch.optim.Adam if name == "adam" else torch.optim.AdamW
    return cls(params, lr=lr, weight_decay=weight_decay, betas=betas, eps=eps)


def build_scheduler(optimizer, name, total_steps, **kwargs):
    if name is None:
        return None
    if name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=total_steps, **kwargs)
    raise ValueError(f"Lịch tốc độ học không hỗ trợ: {name}")


def clip_gradients(params, max_norm):
    params = [p for p in params if p.grad is not None]
    if not params:
        return 0.0
    norm = torch.linalg.vector_norm(torch.stack([
        torch.linalg.vector_norm(p.grad.detach().float()) for p in params])).item()
    # Không biến gradient inf thành nan: GradScaler sẽ bỏ bước tràn số FP16.
    if max_norm is not None and math.isfinite(norm):
        if max_norm <= 0:
            raise ValueError("Ngưỡng cắt gradient phải lớn hơn 0")
        torch.nn.utils.clip_grad_norm_(params, max_norm)
    return float(norm)
