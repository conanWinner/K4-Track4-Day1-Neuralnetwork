"""Lưu kết quả đo và điền mẫu Excel của bài bằng openpyxl (GUIDE Part 4)."""
from pathlib import Path
import json
import math
import openpyxl
from openpyxl.workbook.properties import CalcProperties


def save_result(result, results_dir="../results"):
    path = Path(results_dir) / f"{result['cfg']['exp_id']}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {k: result[k] for k in ("cfg", "history", "summary")}
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    return str(path)


def load_results(results_dir="../results"):
    results = []
    for path in sorted(Path(results_dir).glob("*.json")):
        r = json.loads(path.read_text())
        if {"cfg", "history", "summary"} <= r.keys():
            results.append(r)
    return results


def to_row(result, eval_scores=None, notes=""):
    cfg, summary = result["cfg"], result["summary"]
    row = {**cfg, **summary, "hidden": "-".join(map(str,cfg["hidden"])),
           "clip_norm": cfg["clip_norm"] if cfg["clip_norm"] is not None else "none",
           "figure_file": f"figures/{cfg['exp_id']}.png"}
    row["loss"] = cfg["loss"].upper()
    row["optimizer"] = {"sgd":"SGD", "sgd_momentum":"SGD+momentum", "adam":"Adam", "adamw":"AdamW"}[cfg["optimizer"]]
    row["diverged"] = "Y" if summary["diverged"] else "N"
    row["notes"] = " ".join(filter(None, [cfg.get("notes", ""), notes]))
    if eval_scores is not None:
        row.update(eval_acc=eval_scores["accuracy"], eval_macro_f1=eval_scores["macro_f1"])
    if summary["diverged"]:
        row["notes"] += f" Dừng sớm: {summary['completed_epochs']}/{cfg['epochs']} epoch hoàn tất."
    if summary["peak_mem_MB"] is None:
        row["notes"] += " Không đo bộ nhớ GPU vì thiết bị không phải CUDA."
    return row


def write_xlsx(rows, template_path, out_path, group_notes=None, health=None):
    rows = sorted(rows, key=lambda r: (r["group"] != "baseline", r["seed"] if r["group"] == "baseline" else 0))
    ids = [r["exp_id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("exp_id bị lặp")
    if len(rows) > 60:
        raise ValueError("Kế hoạch hiện tại vượt 60 dòng của mẫu; cần mở rộng phạm vi công thức")
    wb = openpyxl.load_workbook(template_path)
    assert wb.sheetnames == ["Legend", "Experiments", "Seeds", "Summary"]
    ws = wb["Experiments"]
    headers = [c.value for c in ws[1]]
    for i, row in enumerate(rows, 2):
        for col, key in enumerate(headers, 1):
            if ws.cell(i,col).data_type == "f":
                continue
            value = row.get(key)
            if isinstance(value, float) and not math.isfinite(value):
                value = None
            ws.cell(i,col,value)
    seeds = wb["Seeds"]
    baseline_ids = [r["exp_id"] for r in rows if r["group"] == "baseline"]
    for i in range(2,7):
        seeds.cell(i,1).value = baseline_ids[i-2] if i-2 < len(baseline_ids) else None
    for i in range(2,12):
        group = wb["Summary"].cell(i,1).value
        wb["Summary"].cell(i,8).value = (group_notes or {}).get(group,"Không chạy nhóm này.")
        wb["Summary"].cell(i,8).alignment = openpyxl.styles.Alignment(wrap_text=True, vertical="top")
        wb["Summary"].row_dimensions[i].height = 65
    if health:
        legend = wb["Legend"]
        start = legend.max_row + 3
        legend.cell(start,1,"Kiểm tra P1 (nguồn: results/p1_health.json)")
        for i,key in enumerate(("num_params","step0_val_loss","overfit_steps","overfit_loss","overfit_accuracy"),start+1):
            legend.cell(i,1,key)
            legend.cell(i,2,health[key])
    wb.calculation = CalcProperties(calcId=0, fullCalcOnLoad=True)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    wb.save(out_path)
