"""Kế hoạch P2–P3, dự đoán viết trước, chọn cấu hình chỉ bằng validation."""
from pathlib import Path
import json
import time
import numpy as np
import torch
from train import DEFAULT_CFG, run_experiment
from plots import plot_run, plot_compare
from results_table import save_result

HYPOTHESES = {
    "hparam": "Tốc độ học quá thấp hội tụ chậm, quá cao có thể dao động. Batch lớn giảm số cập nhật mỗi epoch và có thể giảm chất lượng sau cùng 20 epoch.",
    "baseline": "M-base với SGD momentum và đầu vào chuẩn hoá sẽ vượt mốc đoán đa số. Các seed khác nhau tạo độ nhiễu cần đo.",
    "optimizer": "Adam/AdamW có thể hội tụ nhanh hơn nhờ điều chỉnh bước theo từng tham số. Phải thử ít nhất hai lr mỗi bộ trước khi so sánh. AdamW có weight decay 0.01 nên có thêm yếu tố regularization.",
    "loss": "MSE trên logits và one-hot khác thang đo CE; cùng lr có thể chưa tối ưu cho MSE. So bằng macro-F1, không so giá trị loss trực tiếp.",
    "dropout": "Dropout 0.1/0.3 có thể giảm quá khớp, nhưng cũng có thể làm chậm việc học nếu baseline còn thiếu khớp.",
    "clipping": "Ngưỡng từ p75 gradient baseline sẽ cắt một phần bước. Ở lr tăng 10 lần, clipping có thể giảm đột biến gradient nhưng không đảm bảo cứu được mọi trường hợp.",
    "amp": "FP16 có thể giảm bộ nhớ, chưa chắc nhanh hơn trên mạng nhỏ vì chi phí gọi phép toán/scaler. Chỉ kết luận từ thời gian và bộ nhớ đo được.",
    "init": "Zeros giữ các lớp ẩn ở 0 với ReLU và không phá đối xứng, mạng chỉ học bias đầu ra. Normal std 0.01 làm tín hiệu nhỏ; Xavier và He khác phương sai khởi tạo.",
}


def baseline_noise(results):
    base = [r for r in results if r["cfg"]["group"] == "baseline"]
    return {key: dict(mean=float(np.mean([r["summary"][key] for r in base])),
                     std=float(np.std([r["summary"][key] for r in base], ddof=1)))
            for key in ("val_acc","val_macro_f1","best_val_loss")}


def eligible(result):
    s = result["summary"]
    return not s["diverged"] and s["completed_epochs"] == result["cfg"]["epochs"] and s["best_epoch"] > 0


def choose_final(results):
    # Đây là quyết định cuối cùng trước khi mở tập eval.
    candidates = [r for r in results if eligible(r)]
    return max(candidates, key=lambda r: (r["summary"]["val_macro_f1"], -r["summary"]["best_val_loss"]))


class ExperimentSuite:
    def __init__(self, data, out_dir):
        self.data, self.out = data, Path(out_dir)
        self.results, self.plan, self.skipped = [], [], []

    def run(self, cfg, prediction=None, reference="base-s1", notes=""):
        cfg = {**DEFAULT_CFG, **cfg}
        cfg["notes"] = notes
        entry = dict(cfg=cfg, prediction=prediction or HYPOTHESES[cfg["group"]], reference=reference)
        self.plan.append(entry)
        # Ghi dự đoán trước khi gọi hàm huấn luyện.
        (self.out / "results/experiment_plan.json").write_text(
            json.dumps(self.plan,ensure_ascii=False,indent=2),encoding="utf-8")
        print("\nTHÍ NGHIỆM",cfg["exp_id"],"\nDự đoán:",entry["prediction"],flush=True)
        r = run_experiment(cfg,self.data)
        save_result(r,str(self.out/"results"))
        plot_run(r,str(self.out/"figures"/f"{cfg['exp_id']}.png"))
        self.results.append(r)
        print("Kết quả:",r["summary"],flush=True)
        return r

    def run_baselines(self):
        tunes = [self.run(dict(exp_id=f"lr-sgdm-{lr:g}",group="hparam",
                              description="Chọn lr SGD momentum bằng validation",lr=lr),
                          notes="So 3 lr; mọi lần dùng cùng seed 1, 20 epoch.")
                 for lr in (.01,.03,.1)]
        chosen = choose_final(tunes)
        lr = chosen["cfg"]["lr"]
        self.baseline_cfg = {**DEFAULT_CFG,"lr":lr}
        for seed in (1,2,3):
            self.run({**self.baseline_cfg,"exp_id":f"base-s{seed}","seed":seed},
                     notes="Baseline: 20 epoch, SGD momentum 0.9, He, CE, FP32.")
        self.noise = baseline_noise(self.results)
        print("Độ nhiễu baseline:",self.noise,flush=True)
        assert self.results[-3]["summary"]["val_acc"] > self.data["majority_val_acc"]
        return self.results, self.noise

    def run_topics(self):
        base = self.baseline_cfg
        for optimizer,lrs in (("sgd",(.03,.1)),("adam",(.0003,.001)),("adamw",(.0003,.001))):
            for lr in lrs:
                self.run({**base,"exp_id":f"opt-{optimizer}-{lr:g}","group":"optimizer",
                          "description":f"{optimizer}, lr={lr}","optimizer":optimizer,"lr":lr,
                          "weight_decay":.01 if optimizer=="adamw" else 0.0},
                         notes="Đổi optimizer và lr; AdamW còn đổi weight_decay=0.01. Mỗi optimizer thử 2 lr.")
        self.run({**base,"exp_id":"loss-mse","group":"loss","description":"MSE trên logits và one-hot","loss":"mse"},
                 notes="MSE mean trên N*7 phần tử, không hệ số 1/2. Chỉ đổi loss; lr chưa chỉnh riêng cho MSE.")
        self.run({**base,"exp_id":"batch-2048","group":"hparam","description":"Batch lớn, giữ lr","batch":2048},
                 notes="Chỉ đổi batch: 182 bước/epoch thay vì 727; cùng 20 epoch không cùng số cập nhật.")
        for q in (.1,.3):
            self.run({**base,"exp_id":f"drop-{q}","group":"dropout","description":f"Dropout q={q}","dropout":q},
                     notes="Chỉ đổi dropout; train loss đo khi dropout tắt.")
        baseline = next(r for r in self.results if r["cfg"]["exp_id"]=="base-s1")
        threshold = max(baseline["summary"]["grad_p75"],1e-6)
        self.run({**base,"exp_id":"clip-normal","group":"clipping","description":"Clip ở lr baseline","clip_norm":threshold},
                 notes=f"Chỉ đổi clip_norm={threshold:.6g}, chọn bằng p75 gradient base-s1.")
        high = base["lr"]*10
        for clip in (None,threshold):
            self.run({**base,"exp_id":"highlr-noclip" if clip is None else "highlr-clip",
                      "group":"clipping","description":"Phản chứng clipping ở lr x10","lr":high,"clip_norm":clip},
                     reference="base-s1" if clip is None else "highlr-noclip",
                     notes="So cặp cùng lr cao; chỉ khác clipping trong cặp. Không so trực tiếp với baseline như một thay đổi duy nhất.")
        self.run({**base,"exp_id":"amp-fp16","group":"amp","description":"FP16 + GradScaler","precision":"fp16"},
                 notes="Chỉ đổi precision; unscale trước đo/cắt gradient. Tham số vẫn FP32.")
        if torch.cuda.is_bf16_supported():
            self.run({**base,"exp_id":"amp-bf16","group":"amp","description":"BF16","precision":"bf16"},
                     notes="Chỉ đổi precision, không dùng loss scaling cho BF16.")
        else:
            self.skipped.append(dict(exp_id="amp-bf16",reason="GPU không hỗ trợ BF16; không giả lập kết quả."))
        for init in ("zeros","normal","xavier"):
            self.run({**base,"exp_id":f"init-{init}","group":"init","description":f"Khởi tạo {init}","init":init},
                     notes="Chỉ đổi init; bias=0. Std activation sau Linear được lưu trong JSON. Xavier Var=2/(fan_in+fan_out).")
        (self.out/"results/skipped.json").write_text(json.dumps(self.skipped,ensure_ascii=False,indent=2))
        for group in HYPOTHESES:
            subset=[baseline]+[r for r in self.results if r["cfg"]["group"]==group and r is not baseline]
            plot_compare(subset,"val_macro_f1",str(self.out/"figures"/f"compare_{group}.png"),group)
        return self.results
