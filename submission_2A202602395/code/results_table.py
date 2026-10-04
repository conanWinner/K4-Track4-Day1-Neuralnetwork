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
        if isinstance(r, dict) and {"cfg", "history", "summary"} <= r.keys():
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


def write_xlsx(rows, template_path, out_path, group_notes=None, health=None,
               results=None, environment=None, eval_scores=None, plan=None):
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
        for i,key in enumerate(("seed","num_params","ln7","step0_val_loss","overfit_steps","overfit_loss","overfit_accuracy"),start+1):
            legend.cell(i,1,key)
            legend.cell(i,2,health[key])
    if results:
        write_report_evidence(wb, results, environment or {}, eval_scores or {}, plan or [])
    wb.calculation = CalcProperties(calcId=0, fullCalcOnLoad=True)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    wb.save(out_path)


def write_report_evidence(wb, results, environment, eval_scores, plan):
    """Số liệu bổ sung trong Legend, giữ nguyên 4 sheet và cột Experiments."""
    from openpyxl.styles import Alignment, Font, PatternFill
    ws = wb["Legend"]
    start = ws.max_row + 3
    ws.cell(start, 1, "Số liệu báo cáo")
    entries = []

    def add(metric, value, source):
        entries.append((metric, value, source))

    for key, value in environment.items():
        add(key, value, "code/lab.ipynb: môi trường/P0")
    for key, value in dict(original_train=464809, train=371847, val=92962,
                           eval=116203, val_fraction=.2, split_seed=42,
                           numeric_features=10, binary_features=44,
                           input_features=54, classes=7, overfit_samples=20).items():
        add(key, value, "code/lab.ipynb: P0/P1")
    baseline = next(r for r in results if r["cfg"]["exp_id"] == "base-s1")
    refs = {p["cfg"]["exp_id"]: p["reference"] for p in plan}
    lookup = {r["cfg"]["exp_id"]: r for r in results}
    for result in results:
        rid = result["cfg"]["exp_id"]
        summary, history = result["summary"], result["history"]
        source = f"results/{rid}.json"
        reference = lookup.get(refs.get(rid), baseline)
        add(f"{rid}: reference", reference["cfg"]["exp_id"], "results/experiment_plan.json")
        add(f"{rid}: delta_F1_vs_reference", summary["val_macro_f1"] - reference["summary"]["val_macro_f1"], source)
        add(f"{rid}: clip_fraction_mean", sum(history["clip_fraction"]) / len(history["epoch"]) if history["epoch"] else None, source)
        add(f"{rid}: speed_vs_FP32", baseline["summary"]["time_per_epoch_s"] / summary["time_per_epoch_s"] if summary["time_per_epoch_s"] else None, source)
        add(f"{rid}: grad_max_all_epochs", max(history["grad_max"]) if history["epoch"] else None, source)
        for key in ("train_metric_samples", "grad_p75"):
            add(f"{rid}: {key}", summary[key], source)
        for layer, value in enumerate(summary["activation_std"], 1):
            add(f"{rid}: Linear{layer}_std", value, source)
        for key in ("train_loss", "val_loss", "val_acc", "val_macro_f1", "update_steps"):
            if history["epoch"]:
                for pos, label in ((0, "first"), (-1, "last")):
                    add(f"{rid}: {key}_{label}", history[key][pos], source)
    from report import eval_error_details
    for rid, scores in eval_scores.items():
        source = "eval_baseline.json" if rid == "base-s1" else "eval_result.json"
        for key, value in eval_error_details(scores).items():
            add(f"{rid}: {key}", value, source)
        for item in scores["per_class"]:
            for key in ("support", "precision", "recall", "f1"):
                add(f"{rid}: class{item['cls']}_{key}", item[key], source)
        for true_class, row in enumerate(scores["confusion_matrix"]):
            for pred_class, count in enumerate(row):
                add(f"{rid}: confusion_{true_class}_{pred_class}", count, source)
        add(f"{rid}: val_minus_eval_F1", lookup[rid]["summary"]["val_macro_f1"] - scores["macro_f1"], source)
        add(f"{rid}: delta_eval_F1_vs_baseline", scores["macro_f1"] - eval_scores["base-s1"]["macro_f1"], source)
    for row, values in enumerate([("Metric / exp_id", "Value", "Source"), *entries], start + 1):
        for col, value in enumerate(values, 1):
            cell = ws.cell(row, col, value)
            cell.alignment = Alignment(vertical="top", wrap_text=True)
            if isinstance(value, float):
                cell.number_format = "0.000000"
            elif isinstance(value, int):
                cell.number_format = "#,##0"
            if row == start + 1:
                cell.font = Font(bold=True, color="FFFFFF")
                cell.fill = PatternFill("solid", fgColor="1F4E78")
        ws.row_dimensions[row].height = 34
