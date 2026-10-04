"""Chấm cuối, tạo báo cáo và kiểm tra tính nhất quán sản phẩm nộp."""
from pathlib import Path
import json
import subprocess
import sys
import numpy as np
import openpyxl
import matplotlib.pyplot as plt
from train import final_eval, evaluate
from model import MLP
from experiments import choose_final
from report import group_comments, write_report, experiment_comment
from results_table import to_row, write_xlsx
from submission_io import validate_submission, package_submission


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
        control = next(r for r in results if r["cfg"]["exp_id"] == references[rid]["reference"])
        note = experiment_comment(result, control, suite.noise)
        note+=f" betas={result['cfg']['betas']}, eps={result['cfg']['eps']}, momentum={result['cfg']['momentum']}."
        if rid==selection["exp_id"]:
            note+=" Cấu hình cuối chọn bằng validation."
        rows.append(to_row(result,eval_scores.get(rid),note))
    write_xlsx(rows,str(Path(__file__).with_name("experiment_table_template.xlsx")),
               str(out/"experiments.xlsx"),comments,health,
               results=results, environment=environment, eval_scores=eval_scores, plan=plan)
    write_report(out,results,suite.noise,selected,baseline_score,final_score,health,
                 environment,suite.skipped,plan)
    audit=validate_submission(out)
    print("Kiểm tra sản phẩm nộp:",audit,flush=True)
    return audit
