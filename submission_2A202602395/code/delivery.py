"""Chấm cuối, tạo báo cáo và kiểm tra tính nhất quán sản phẩm nộp."""
from pathlib import Path
import json
import subprocess
import sys
import zipfile
import numpy as np
import openpyxl
import matplotlib.pyplot as plt
from train import final_eval, evaluate
from model import MLP
from experiments import choose_final
from report import group_comments, write_report
from results_table import to_row, write_xlsx


def finish(suite, repo_root, environment):
    out= suite.out
    results=suite.results
    baseline=next(r for r in results if r["cfg"]["exp_id"]=="base-s1")
    selected=choose_final(results)
    selection=dict(exp_id=selected["cfg"]["exp_id"],cfg=selected["cfg"],
                   val_macro_f1=selected["summary"]["val_macro_f1"],
                   criterion="Highest validation macro-F1; epoch picked by minimum validation loss; eval not consulted")
    (out/"results/selection.json").write_text(json.dumps(selection,ensure_ascii=False,indent=2))
    print("Chốt cấu hình cuối bằng validation:",selection,flush=True)
    eval_scores={}
    for result,stem in ((baseline,"baseline"),(selected,"final")):
        model=MLP(result["cfg"]["hidden"],result["cfg"]["dropout"],result["cfg"]["init"]).to(suite.data["X_val"].device)
        model.load_state_dict(result["best_state"])
        val=evaluate(model,suite.data["X_val"],suite.data["y_val"],result["cfg"]["loss"])
        assert abs(val["macro_f1"]-result["summary"]["val_macro_f1"])<1e-7
        del model
        pred=out/("predictions_eval.csv" if stem=="final" else "predictions_baseline.csv")
        json_path=out/("eval_result.json" if stem=="final" else "eval_baseline.json")
        final_eval(result["cfg"],result,suite.data,str(pred))
        subprocess.run([sys.executable,"scripts/evaluate.py","--pred",str(pred),"--out",str(json_path)],
                       cwd=repo_root,check=True)
        eval_scores[result["cfg"]["exp_id"]]=json.loads(json_path.read_text())
    baseline_score=json.loads((out/"eval_baseline.json").read_text())
    final_score=json.loads((out/"eval_result.json").read_text())
    cm=np.array(final_score["confusion_matrix"])
    fig,ax=plt.subplots(figsize=(7,6))
    image=ax.imshow(cm,cmap="Blues")
    for i in range(7):
        for j in range(7):
            ax.text(j,i,str(cm[i,j]),ha="center",va="center",fontsize=8,
                    color="white" if cm[i,j]>cm.max()/2 else "black")
    ax.set(xlabel="Predicted class",ylabel="True class",title="Final eval confusion matrix",
           xticks=range(7),yticks=range(7))
    fig.colorbar(image,ax=ax)
    fig.tight_layout()
    fig.savefig(out/"figures/confusion_eval.png",dpi=150)
    plt.close(fig)
    comments=group_comments(results,suite.noise)
    health=json.loads((out/"results/p1_health.json").read_text())
    plan=suite.plan
    references={p["cfg"]["exp_id"]:p for p in plan}
    rows=[]
    for result in results:
        rid=result["cfg"]["exp_id"]
        note=f"Đối chứng: {references[rid]['reference']}. " + comments[result["cfg"]["group"]]
        note+=f" betas={result['cfg']['betas']}, eps={result['cfg']['eps']}, momentum={result['cfg']['momentum']}."
        if rid==selection["exp_id"]:
            note+=" Cấu hình cuối chọn bằng validation."
        rows.append(to_row(result,eval_scores.get(rid),note))
    write_xlsx(rows,str(Path(repo_root)/"templates/experiment_table_template.xlsx"),
               str(out/"experiments.xlsx"),comments,health)
    write_report(out,results,suite.noise,selected,baseline_score,final_score,health,
                 environment,suite.skipped,plan)
    audit=validate_submission(out)
    print("Kiểm tra sản phẩm nộp:",audit,flush=True)
    return audit


def validate_submission(out_dir):
    import csv
    import ast
    out=Path(out_dir)
    required=["REPORT.md","experiments.xlsx","predictions_eval.csv","eval_result.json","code/lab.ipynb"]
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
