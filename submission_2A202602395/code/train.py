"""Vòng huấn luyện duy nhất cho mọi thí nghiệm; chỉ chọn bằng validation."""
from __future__ import annotations
from contextlib import nullcontext
from pathlib import Path
import csv
import math
import random
import time
import numpy as np
import torch
import torch.nn.functional as F
from data import iterate_batches
from model import MLP, EXPECTED_PARAMS, count_params, activation_stats
from optimizer import build_optimizer, build_scheduler, clip_gradients

DEFAULT_CFG = dict(
    exp_id="base-s1", group="baseline", description="Baseline M-base",
    loss="ce", optimizer="sgd_momentum", lr=None, weight_decay=0.0,
    momentum=0.9, betas=(0.9, 0.999), eps=1e-8, batch=512, epochs=20,
    hidden=(256, 128), dropout=0.0, init="he", clip_norm=None,
    precision="fp32", seed=1, scheduler=None,
)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def macro_f1_from_confusion(cm):
    cm = np.asarray(cm, dtype=np.float64)
    tp = np.diag(cm)
    denominator = cm.sum(0) + cm.sum(1)
    return float(np.divide(2 * tp, denominator, out=np.zeros(7),
                           where=denominator > 0).mean())


def compute_loss(logits, y, loss_name):
    if loss_name == "ce":
        return F.cross_entropy(logits.float(), y)
    if loss_name == "mse":
        # Trung bình trên N*7 phần tử, không hệ số 1/2, trên logit thô.
        return F.mse_loss(logits.float(), F.one_hot(y, 7).float())
    raise ValueError(f"Hàm mất mát không hỗ trợ: {loss_name}")


@torch.no_grad()
def predict(model, X, batch_size=8192):
    model.eval()
    if not len(X):
        return torch.empty(0, dtype=torch.int64, device=X.device)
    return torch.cat([model(X[i:i+batch_size]).argmax(1)
                      for i in range(0, len(X), batch_size)])


@torch.no_grad()
def evaluate(model, X, y, loss_name="ce", batch_size=8192):
    model.eval()
    if len(X) == 0 or len(X) != len(y):
        raise ValueError("Tập đánh giá rỗng hoặc X/y khác kích thước")
    total_loss = torch.zeros((), device=X.device)
    cm = torch.zeros(49, device=X.device, dtype=torch.int64)
    for xb, yb in iterate_batches(X, y, batch_size, shuffle=False):
        logits = model(xb)
        total_loss += compute_loss(logits, yb, loss_name) * len(yb)
        pred = logits.argmax(1)
        cm += torch.bincount(yb * 7 + pred, minlength=49)
    cm = cm.reshape(7, 7).cpu().numpy()
    return dict(loss=float(total_loss.item() / len(y)),
                acc=float(np.trace(cm) / len(y)),
                macro_f1=macro_f1_from_confusion(cm))


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def run_experiment(cfg, data):
    cfg = {**DEFAULT_CFG, **cfg}
    set_seed(cfg["seed"])
    device = data["X_tr"].device
    precision = cfg["precision"]
    if precision not in ("fp32", "fp16", "bf16"):
        raise ValueError("precision không hợp lệ")
    if precision != "fp32" and device.type != "cuda":
        raise ValueError("Thí nghiệm mixed precision yêu cầu GPU CUDA")
    if precision == "bf16" and not torch.cuda.is_bf16_supported():
        raise ValueError("GPU không hỗ trợ BF16")
    model = MLP(cfg["hidden"], cfg["dropout"], cfg["init"]).to(device)
    assert count_params(model) == EXPECTED_PARAMS[tuple(cfg["hidden"])]
    optimizer = build_optimizer(cfg["optimizer"], model.parameters(), cfg["lr"],
                                cfg["weight_decay"], cfg["momentum"],
                                cfg["betas"], cfg["eps"])
    total_steps = math.ceil(len(data["X_tr"]) / cfg["batch"]) * cfg["epochs"]
    scheduler = build_scheduler(optimizer, cfg["scheduler"], total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=precision == "fp16")
    generator = (torch.Generator(device=device).manual_seed(cfg["seed"])
                 if device.type != "mps" else None)
    # Cùng 50.000 mẫu đầu của split train cố định cho mọi thí nghiệm.
    X_log, y_log = data["X_tr"][:50000], data["y_tr"][:50000]
    initial = evaluate(model, data["X_val"], data["y_val"], cfg["loss"])
    initial_activation = activation_stats(model, data["X_val"][:1024])
    best_loss, best_epoch = initial["loss"], 0
    best_metrics = initial.copy()
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    history = {k: [] for k in ("epoch", "train_loss", "val_loss", "val_acc",
               "val_macro_f1", "grad_norm", "grad_max", "clip_fraction",
               "epoch_time_s", "update_steps")}
    diverged, overflow_steps = False, 0
    gradient_samples = []
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for epoch in range(1, cfg["epochs"] + 1):
        _sync(device)
        started = time.perf_counter()
        model.train()
        norms, steps, clipped = [], 0, 0
        for xb, yb in iterate_batches(data["X_tr"], data["y_tr"], cfg["batch"], generator):
            optimizer.zero_grad(set_to_none=True)
            context = (nullcontext() if precision == "fp32" else
                       torch.autocast("cuda", dtype=torch.float16 if precision == "fp16"
                                      else torch.bfloat16))
            with context:
                loss = compute_loss(model(xb), yb, cfg["loss"])
            if not torch.isfinite(loss).item():
                diverged = True
                break
            scaler.scale(loss).backward()
            # Unscale cả khi chỉ đo norm, tránh log gradient đã nhân scale.
            scaler.unscale_(optimizer)
            gn = clip_gradients(model.parameters(), cfg["clip_norm"])
            if not math.isfinite(gn):
                if precision == "fp16":
                    overflow_steps += 1
                    scaler.step(optimizer)
                    scaler.update()
                    continue
                diverged = True
                break
            norms.append(gn)
            gradient_samples.append(gn)
            if cfg["clip_norm"] is not None and gn > cfg["clip_norm"]:
                clipped += 1
            scaler.step(optimizer)
            scaler.update()
            if scheduler:
                scheduler.step()
            steps += 1
        if diverged:
            print(f"{cfg['exp_id']}: dừng do loss/gradient không hữu hạn", flush=True)
            break
        tr = evaluate(model, X_log, y_log, cfg["loss"])
        val = evaluate(model, data["X_val"], data["y_val"], cfg["loss"])
        if not all(math.isfinite(v) for v in (tr["loss"], val["loss"])):
            diverged = True
            break
        _sync(device)
        values = dict(epoch=epoch, train_loss=tr["loss"], val_loss=val["loss"],
                      val_acc=val["acc"], val_macro_f1=val["macro_f1"],
                      grad_norm=float(np.mean(norms)) if norms else 0.0,
                      grad_max=max(norms, default=0.0),
                      clip_fraction=clipped / max(steps, 1),
                      epoch_time_s=time.perf_counter() - started, update_steps=steps)
        for key, value in values.items():
            history[key].append(value)
        if val["loss"] < best_loss:
            best_loss, best_epoch, best_metrics = val["loss"], epoch, val
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if epoch == 1 or epoch % 5 == 0:
            print(f"{cfg['exp_id']} {epoch}/{cfg['epochs']}: val_loss={val['loss']:.4f} "
                  f"F1={val['macro_f1']:.4f} t={values['epoch_time_s']:.1f}s", flush=True)
    summary = dict(step0_loss=initial["loss"], best_val_loss=best_loss,
                   best_epoch=best_epoch, val_acc=best_metrics["acc"],
                   val_macro_f1=best_metrics["macro_f1"], diverged=diverged,
                   final_train_loss=history["train_loss"][-1] if history["epoch"] else None,
                   final_val_loss=history["val_loss"][-1] if history["epoch"] else None,
                   time_per_epoch_s=float(np.mean(history["epoch_time_s"])) if history["epoch"] else None,
                   peak_mem_MB=torch.cuda.max_memory_allocated(device)/2**20 if device.type == "cuda" else None,
                   grad_p75=float(np.quantile(gradient_samples, .75)) if gradient_samples else None,
                   activation_std=initial_activation, overflow_steps=overflow_steps,
                   train_metric_samples=len(X_log), completed_epochs=len(history["epoch"]))
    return dict(cfg=cfg, history=history, summary=summary, best_state=best_state)


def write_predictions(row_id, preds, path):
    row_id, preds = np.asarray(row_id), np.asarray(preds)
    if row_id.shape != preds.shape or len(np.unique(row_id)) != len(row_id):
        raise ValueError("row_id/pred không cùng kích thước hoặc row_id bị lặp")
    if not np.array_equal(preds, preds.astype(np.int64)) or not ((preds >= 0) & (preds <= 6)).all():
        raise ValueError("pred phải là số nguyên 0..6")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["row_id", "pred"])
        writer.writerows(zip(row_id.astype(np.int64), preds.astype(np.int64)))


def final_eval(cfg, result, data, pred_path):
    model = MLP(cfg["hidden"], cfg["dropout"], cfg["init"]).to(data["X_eval"].device)
    model.load_state_dict(result["best_state"])
    preds = predict(model, data["X_eval"]).cpu().numpy()
    write_predictions(data["eval_row_id"], preds, pred_path)
