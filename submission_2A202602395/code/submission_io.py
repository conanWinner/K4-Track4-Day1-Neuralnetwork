"""Kiểm tra và đóng gói bài nộp, không cần PyTorch hay GPU."""
from pathlib import Path
import json
import zipfile
import openpyxl

def validate_submission(out_dir):
    import csv
    import ast
    out=Path(out_dir)
    required=["REPORT.md","experiments.xlsx","predictions_eval.csv","eval_result.json","code/lab.ipynb"]
    required += [f"code/{name}" for name in (
        "data.py", "model.py", "optimizer.py", "train.py", "plots.py",
        "results_table.py", "experiment_table_template.xlsx")]
    assert all((out/p).is_file() for p in required)
    wb=openpyxl.load_workbook(out/"experiments.xlsx",data_only=False)
    assert wb.sheetnames==["Legend","Experiments","Seeds","Summary"]
    ws=wb["Experiments"]
    headers=[c.value for c in ws[1]]
    rows=[dict(zip(headers,[c.value for c in row])) for row in ws.iter_rows(min_row=2) if row[0].value]
    ids=[r["exp_id"] for r in rows]
    assert len(ids)==len(set(ids))
    for row in rows:
        assert (out/row["figure_file"]).is_file()
        result=json.loads((out/"results"/f"{row['exp_id']}.json").read_text())
        assert abs(row["val_macro_f1"]-result["summary"]["val_macro_f1"])<1e-10
    for group in ("loss","optimizer","hparam","dropout","clipping","amp","init"):
        assert any(r["group"]==group for r in rows),group
    eval_result=json.loads((out/"eval_result.json").read_text())
    selection=json.loads((out/"results/selection.json").read_text())
    selected_row=next(r for r in rows if r["exp_id"]==selection["exp_id"])
    assert abs(selected_row["eval_macro_f1"]-eval_result["macro_f1"])<1e-10
    assert abs(selected_row["eval_acc"]-eval_result["accuracy"])<1e-10
    assert {r["exp_id"] for r in rows if r["eval_macro_f1"] is not None} <= {"base-s1",selection["exp_id"]}
    with open(out/"predictions_eval.csv") as f:
        reader=csv.DictReader(f); preds=list(reader)
        assert reader.fieldnames==["row_id","pred"]
    assert len(preds)==116203 and len({r['row_id'] for r in preds})==116203
    assert all(0<=int(r['pred'])<=6 for r in preds)
    for p in (out/"code").glob('*.py'):
        tree=ast.parse(p.read_text())
        assert not any(isinstance(node,ast.Raise) and isinstance(node.exc,ast.Name)
                       and node.exc.id == "NotImplementedError" for node in ast.walk(tree))
    return dict(experiments=len(rows),topics=7,prediction_rows=len(preds),
                selected_exp_id=selection["exp_id"],eval_macro_f1=eval_result["macro_f1"],
                eval_accuracy=eval_result["accuracy"])


def package_submission(out_dir):
    out=Path(out_dir)
    archive=out.parent/f"{out.name}.zip"
    # Danh sách cho phép: không đưa dữ liệu, cache hay trọng số vào ZIP.
    with zipfile.ZipFile(archive,"w",zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.rglob('*')):
            if not p.is_file():
                continue
            rel=p.relative_to(out)
            if '__pycache__' in rel.parts or '.ipynb_checkpoints' in rel.parts:
                continue
            if p.suffix not in ('.py','.ipynb','.md','.xlsx','.csv','.json','.png','.txt'):
                continue
            if p.name=='kernel-metadata.json':
                continue
            z.write(p,Path(out.name)/rel)
    return archive
