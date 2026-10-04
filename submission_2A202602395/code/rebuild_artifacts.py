"""Tạo lại báo cáo/Excel/ZIP từ số đo đã lưu, không train hoặc chấm eval lại.

Chạy: python submission_2A202602395/code/rebuild_artifacts.py
"""
from pathlib import Path
import json
from report import group_comments, write_report, experiment_comment
from results_table import load_results, to_row, write_xlsx
from submission_io import validate_submission, package_submission


def rebuild(out):
    out = Path(out).resolve()
    # Giữ thứ tự thực thi thật của notebook; không chọn lại mô hình sau eval.
    plan = json.loads((out / "results/experiment_plan.json").read_text())
    lookup = {r["cfg"]["exp_id"]: r for r in load_results(out / "results")}
    results = [lookup[p["cfg"]["exp_id"]] for p in plan]
    selected_id = json.loads((out / "results/selection.json").read_text())["exp_id"]
    selected = lookup[selected_id]
    baseline = json.loads((out / "eval_baseline.json").read_text())
    final = json.loads((out / "eval_result.json").read_text())
    eval_scores = {"base-s1": baseline, selected_id: final}
    health = json.loads((out / "results/p1_health.json").read_text())
    seeds = [r["summary"] for r in results if r["cfg"]["group"] == "baseline"]
    import numpy as np
    noise = {k: {"mean": float(np.mean([r[k] for r in seeds])),
                 "std": float(np.std([r[k] for r in seeds], ddof=1))}
             for k in ("val_acc", "val_macro_f1")}
    # Khôi phục số đo môi trường đã lưu trong notebook, không dùng máy tái tạo.
    notebook = json.loads((out / "code/lab.ipynb").read_text())
    outputs = "".join("".join(o.get("text", [])) for c in notebook["cells"]
                      for o in c.get("outputs", []))
    import re
    match = re.search(r"majority_val_acc[^\n]*?([0-9]+\.[0-9]+)", outputs)
    if match:
        majority = float(match.group(1))
    else:
        match = re.search(r"[^\n]*(?:đa số|Majority)[^\n]*?([0-9]+\.[0-9]+)", outputs, re.I)
        if not match:
            raise ValueError("Thiếu số đo majority_val_acc trong output P0")
        majority = float(match.group(1))
    provenance = json.loads((out / "results/run_provenance.json").read_text())
    environment = {"gpu": provenance["gpu"], "torch": provenance["torch"],
                   "majority_val_acc": majority}
    comments = group_comments(results, noise)
    references = {p["cfg"]["exp_id"]: p["reference"] for p in plan}
    rows = []
    for result in results:
        cfg = result["cfg"]
        rid = cfg["exp_id"]
        note = experiment_comment(result, lookup[references[rid]], noise)
        note += f" betas={cfg['betas']}, eps={cfg['eps']}, momentum={cfg['momentum']}."
        if rid == selected_id:
            note += " Cấu hình cuối chọn bằng validation."
        rows.append(to_row(result, eval_scores.get(rid), note))
    write_xlsx(rows, Path(__file__).with_name("experiment_table_template.xlsx"),
               out / "experiments.xlsx", comments, health, results, environment, eval_scores, plan)
    skipped = json.loads((out / "results/skipped.json").read_text())
    write_report(out, results, noise, selected, baseline, final, health, environment, skipped, plan)
    print(validate_submission(out))
    print("ZIP:", package_submission(out))


if __name__ == "__main__":
    rebuild(Path(__file__).resolve().parent.parent)
