"""Báo cáo có số đo và nhận xét định lượng; không tạo số liệu giả."""
from pathlib import Path
import json
import numpy as np
from hypotheses import HYPOTHESES

MECHANISMS = {
 "loss":"CE dùng logit và nhãn lớp. MSE dùng trung bình sai số bình phương trên 7 logit so với one-hot, vì vậy thay đổi cả thang loss và gradient. Không so giá trị loss CE với MSE; lr của MSE chưa được chỉnh riêng là hạn chế.",
 "optimizer":"Momentum tích luỹ hướng gradient. Adam điều chỉnh bước theo các moment của gradient. AdamW tách weight decay khỏi gradient. Kết quả trong lưới lr này không chứng minh bộ tối ưu luôn tốt hơn với mọi lr. AdamW còn thay weight decay nên chưa tách riêng được tác động này.",
 "hparam":"Batch 2048 có 182 bước/epoch, batch 512 có 727 bước/epoch. Cùng 20 epoch không có nghĩa cùng số cập nhật, nên có thể học chậm hơn dù epoch nhanh hơn. Các lần chọn lr giữ các yếu tố khác cố định.",
 "dropout":"Dropout tắt ngẫu nhiên nơ-ron lúc train, thêm nhiễu và hạn chế phụ thuộc vào một vài nơ-ron. Train loss ở đây đo với dropout tắt. Nếu mô hình chưa quá khớp, dropout có thể làm thiếu khớp hơn.",
 "clipping":"Clipping nhân gradient với min(1,c/norm), giảm bước cập nhật lớn. Ngưỡng c lấy p75 gradient baseline. Cần so highlr-clip với highlr-noclip ở cùng lr, và kiểm tra clip_fraction để biết kỹ thuật thực sự hoạt động.",
 "amp":"FP16 có khoảng biểu diễn hẹp nên cần loss scaling; gradient được unscale trước khi đo/cắt. BF16 có khoảng biểu diễn rộng hơn và thường không cần scaler. Mạng nhỏ còn chịu chi phí gọi phép toán và đồng bộ, nên không mặc định mixed precision nhanh hơn.",
 "init":"Zeros với ReLU(0) làm các lớp ẩn không nhận gradient hữu ích; bias đầu ra vẫn có thể học tần suất lớp. He dùng Var=2/fan_in cho ReLU; Xavier dùng Var=2/(fan_in+fan_out). Mạng này chỉ có hai lớp ẩn nên chưa chứng minh hiện tượng ở mạng rất sâu.",
}


def group_comments(results, noise):
    base = next(r for r in results if r["cfg"]["exp_id"]=="base-s1")
    threshold = 2*noise["val_macro_f1"]["std"]
    comments = {}
    for group in HYPOTHESES:
        members = [r for r in results if r["cfg"]["group"]==group]
        if not members:
            comments[group]="Không có kết quả đo."
            continue
        best=max(members,key=lambda r:r["summary"]["val_macro_f1"])
        delta=best["summary"]["val_macro_f1"]-base["summary"]["val_macro_f1"]
        comments[group]=(f"{best['cfg']['exp_id']}: val F1={best['summary']['val_macro_f1']:.4f}, "
                         f"Δ so base-s1={delta:+.4f}, 2σ={threshold:.4f}. "
                         +("Độ lớn chênh lệch vượt ngưỡng nhiễu tham khảo." if abs(delta)>threshold
                           else "Chênh lệch chưa vượt nhiễu tham khảo."))
    return comments


def experiment_comment(result, reference, noise):
    """Nhận xét đúng thí nghiệm và đối chứng, không chép kết quả tốt nhất nhóm."""
    rid = result["cfg"]["exp_id"]
    control = reference["cfg"]["exp_id"]
    delta = result["summary"]["val_macro_f1"] - reference["summary"]["val_macro_f1"]
    threshold = 2 * noise["val_macro_f1"]["std"]
    verdict = "vượt nhiễu tham khảo" if abs(delta) > threshold else "chưa vượt nhiễu tham khảo"
    direction = "cao hơn" if delta > 0 else "thấp hơn" if delta < 0 else "bằng"
    return (f"{rid} so {control}: val F1 {direction}, Δ={delta:+.6f}; "
            f"2σ={threshold:.6f}, {verdict}. Một seed không chứng minh nhân quả.")


def eval_error_details(scores):
    cm = np.array(scores["confusion_matrix"])
    weakest = min(scores["per_class"], key=lambda v: v["f1"])
    cls = weakest["cls"]
    errors = cm[cls].copy()
    errors[cls] = 0
    missed = int(errors.sum())
    return dict(cls=cls, support_fraction=weakest["support"] / int(cm.sum()),
                false_negatives=missed, false_positives=int(cm[:, cls].sum()-cm[cls, cls]),
                confused_with=int(errors.argmax()), confused_count=int(errors.max()),
                dominant_error_fraction=float(errors.max()/missed) if missed else 0.0)


def write_report(out_dir, results, noise, selected, baseline_eval, final_eval, health,
                 environment, skipped, plan):
    """Báo cáo ngắn; số liệu chi tiết và nguồn giữ trong Excel/JSON."""
    out = Path(out_dir)
    lookup = {r["cfg"]["exp_id"]: r for r in results}
    base = lookup["base-s1"]
    cfg, h = base["cfg"], base["history"]
    threshold = 2 * noise["val_macro_f1"]["std"]
    refs = {p["cfg"]["exp_id"]: p["reference"] for p in plan}
    lines = ["# Lab Day 1 — Đoàn Quang Thắng — 2A202602395", "",
             "## 1. Thiết lập", "",
             f"Kaggle, {environment['gpu']}, PyTorch {environment['torch']}. CoverType: "
             "464.809 train gốc / 116.203 eval; val phân tầng 20%, seed 42 → 371.847 train / 92.962 val. "
             "Chuẩn hoá 10 cột số bằng train; giữ 44 cột nhị phân. "
             f"Mốc đoán đa số val={environment['majority_val_acc']:.6f}.",
             f"M-base 54→256→128→7, 47.879 tham số; CE, SGD momentum 0,9, lr={cfg['lr']}, "
             "batch 512, 20 epoch, He, FP32, không dropout/clip. Train loss đo ở eval mode trên cùng "
             "50.000 mẫu. Mọi số đo và nguồn: Experiments/Seeds/Legend trong experiments.xlsx.", "",
             "## 2. Kiểm tra ban đầu và độ nhiễu", "",
             f"Logits (B,7), mọi tham số có gradient khác 0. P1 seed 42: loss bước 0={health['step0_val_loss']:.6f} "
             f"so ln(7)={health['ln7']:.6f}. Logit He không đồng đều nên loss cao hơn mốc đồng đều. "
             f"Học thuộc 20 mẫu: loss={health['overfit_loss']:.6f}, accuracy={health['overfit_accuracy']:.0%}, "
             f"{health['overfit_steps']} bước.", "", "![P1](figures/p1_overfit20.png)", "",
             f"Baseline 3 seed: val accuracy={noise['val_acc']['mean']:.6f}±{noise['val_acc']['std']:.6f}; "
             f"macro-F1={noise['val_macro_f1']['mean']:.6f}±{noise['val_macro_f1']['std']:.6f}; 2σ={threshold:.6f}. "
             "Đây là ngưỡng nhiễu tham khảo, không phải kiểm định thống kê.",
             f"base-s1: train loss {h['train_loss'][0]:.5f}→{h['train_loss'][-1]:.5f}; "
             f"val loss {h['val_loss'][0]:.5f}→{h['val_loss'][-1]:.5f}, thấp nhất ở epoch "
             f"{base['summary']['best_epoch']}. Val loss cuối nhích lên, phù hợp quá khớp nhẹ. "
             "Chọn checkpoint bằng val loss; đường loss/gradient đầy đủ ở figures/base-s1.png.", "",
             "## 3. Kết quả theo chủ đề", ""]
    mechanisms = {
        "loss": "CE/MSE khác thang gradient; chỉ so bằng F1. MSE chưa chỉnh lr riêng nên chưa tách tác động loss khỏi độ phù hợp lr.",
        "optimizer": "Mỗi bộ thử ít nhất hai lr. Adam điều chỉnh bước theo moment gradient; AdamW còn thay weight decay=0.01, đã ghi rõ yếu tố kép. Ưu thế Adam chưa vượt nhiễu.",
        "hparam": "Batch 2048 chỉ có 182 bước/epoch so 727 với batch 512: epoch nhanh hơn nhưng ít cập nhật hơn. lr nhỏ học chậm trong ngân sách 20 epoch.",
        "dropout": "Dropout thêm nhiễu lúc train. Gap loss nhỏ hơn không đảm bảo F1 tốt hơn; dropout mạnh có thể làm thiếu khớp. Train loss đo khi dropout tắt.",
        "clipping": "c lấy p75 gradient base-s1; gradient đo trước clip. So cặp cùng lr cao. Ít bước bị cắt nên chưa đủ bằng chứng clipping là nguyên nhân cải thiện.",
        "amp": "FP16 unscale trước đo/cắt gradient. Mạng nhỏ và dữ liệu đã trên GPU có thể làm overhead lấn lợi ích tính toán; cần profiling để chứng minh.",
        "init": "Zeros/ReLU không phá đối xứng, chỉ bias đầu ra học được. He bù phương sai qua ReLU; Normal/Xavier khác thang tín hiệu. Mạng nông chưa đại diện mạng rất sâu."
    }
    for i, group in enumerate(("loss", "optimizer", "hparam", "dropout", "clipping", "amp", "init"), 1):
        members = [r for r in results if r["cfg"]["group"] == group]
        if not members:
            continue
        best = max(members, key=lambda r: r["summary"]["val_macro_f1"])
        if group == "clipping":
            best = lookup["highlr-clip"]  # phản chứng cùng lr, không so khác lr
        rid = best["cfg"]["exp_id"]
        control = lookup.get(refs.get(rid), base)
        delta = best["summary"]["val_macro_f1"] - control["summary"]["val_macro_f1"]
        verdict = "vượt" if abs(delta) > threshold else "chưa vượt"
        lines += [f"### 3.{i} {group}", "", f"**Dự đoán:** {HYPOTHESES[group]}",
                  "**Đo được:** " + "; ".join(f"{r['cfg']['exp_id']}={r['summary']['val_macro_f1']:.5f}" for r in members) + " (val F1).",
                  f"{rid} so {control['cfg']['exp_id']}: Δ={delta:+.5f}, {verdict} 2σ. " + mechanisms[group]]
        if group == "dropout":
            lines.append("Gap loss val−train: " + "; ".join(
                f"{r['cfg']['exp_id']}={r['summary']['final_val_loss']-r['summary']['final_train_loss']:.5f}"
                for r in [base, *members]) + ".")
        if group == "optimizer":
            lines += ["", "| Bộ / exp_id tốt nhất (seed 1) | lr | val F1 | Δ so SGDM |",
                      "|---|---:|---:|---:|"]
            for opt in ("sgd", "sgd_momentum", "adam", "adamw"):
                candidates = [r for r in results if r["cfg"]["optimizer"] == opt
                              and r["cfg"]["group"] in ("baseline", "hparam", "optimizer")
                              and r["cfg"]["batch"] == 512 and r["cfg"]["seed"] == 1]
                winner = max(candidates, key=lambda r: r["summary"]["val_macro_f1"])
                lines.append(f"| {opt} / {winner['cfg']['exp_id']} | {winner['cfg']['lr']} | "
                             f"{winner['summary']['val_macro_f1']:.5f} | "
                             f"{winner['summary']['val_macro_f1']-base['summary']['val_macro_f1']:+.5f} |")
        if group == "clipping":
            lines.append(f"c={lookup['highlr-clip']['cfg']['clip_norm']:.6f}; tỷ lệ cắt: " + "; ".join(
                f"{r['cfg']['exp_id']}={np.mean(r['history']['clip_fraction']):.1%}" for r in members) + ".")
            lines.append("Đỉnh norm trước clip: " + "; ".join(
                f"{rid}={max(lookup[rid]['history']['grad_max']):.3f}"
                for rid in ("highlr-noclip", "highlr-clip")) +
                ". Vài bước lớn có thể ảnh hưởng cả quỹ đạo học dù tỷ lệ cắt thấp; chưa chứng minh nhân quả.")
        if group == "amp":
            lines.append("Tốc độ so FP32 / bộ nhớ đỉnh: " + "; ".join(
                f"{r['cfg']['exp_id']}={base['summary']['time_per_epoch_s']/r['summary']['time_per_epoch_s']:.3f}× / {r['summary']['peak_mem_MB']:.1f} MB"
                for r in [base, *members]) + ".")
            lines += [x["reason"] for x in skipped]
        if group == "init":
            lines.append("Loss bước 0 và std từng Linear có trong Legend; Normal nhỉnh hơn He nhưng chưa vượt nhiễu.")
        lines += ["", f"![{group}](figures/compare_{group}.png)", ""]
    lines += ["## 4. Đánh giá cuối và phân tích lỗi", "",
              f"Chọn {selected['cfg']['exp_id']} bằng val F1 cao nhất, checkpoint bằng val loss thấp nhất; "
              "ghi selection.json trước eval. Không chỉnh cấu hình sau khi thấy eval.", "",
              "| exp_id | seed | val F1 | eval F1 | eval accuracy |",
              "|---|---:|---:|---:|---:|"]
    for r, e in ((base, baseline_eval), (selected, final_eval)):
        lines.append(f"| {r['cfg']['exp_id']} | {r['cfg']['seed']} | {r['summary']['val_macro_f1']:.6f} | {e['macro_f1']:.6f} | {e['accuracy']:.6f} |")
    same = all(base["cfg"][k] == selected["cfg"][k] for k in
               ("loss", "optimizer", "lr", "weight_decay", "batch", "epochs", "hidden", "dropout", "clip_norm", "precision", "init"))
    lines += ["", f"Δ eval F1={final_eval['macro_f1']-baseline_eval['macro_f1']:+.6f}; "
              f"val−eval F1 cuối={selected['summary']['val_macro_f1']-final_eval['macro_f1']:+.6f}. "
              "Chưa đo nhiễu eval nên không khẳng định cải thiện ổn định.",
              ("Final cùng cấu hình baseline, chỉ khác seed; đây không phải bằng chứng kỹ thuật mới tốt hơn. Chọn seed theo val có thiên lệch lựa chọn."
               if same else "Final khác baseline nhưng chỉ một seed, chưa chứng minh độ ổn định."), "",
              "| Lớp | Support | Precision | Recall | F1 |", "|---|---:|---:|---:|---:|"]
    for v in final_eval["per_class"]:
        lines.append(f"| {v['cls']} | {v['support']} | {v['precision']:.5f} | {v['recall']:.5f} | {v['f1']:.5f} |")
    weak = min(final_eval["per_class"], key=lambda v: v["f1"])
    row = np.array(final_eval["confusion_matrix"])[weak["cls"]].copy()
    row[weak["cls"]] = 0
    details = eval_error_details(final_eval)
    lines += ["", f"Lớp khó nhất {weak['cls']} (F1={weak['f1']:.5f}, {weak['support']} mẫu), "
              f"hay nhầm sang {int(row.argmax())} ({int(row.max())} mẫu). Ít mẫu có thể hạn chế học lớp hiếm; "
              f"lớp này chiếm {details['support_fraction']:.2%} eval, có {details['false_negatives']} mẫu bỏ sót "
              f"và {details['false_positives']} dự đoán dương sai. Nhầm sang lớp {details['confused_with']} chiếm "
              f"{details['dominant_error_fraction']:.2%} số bỏ sót. "
              "Lớp 3 ít mẫu hơn nhưng F1 cao hơn, nên số mẫu không giải thích toàn bộ khó khăn. "
              "Độ giống đặc trưng chỉ là giả thuyết; hướng tiếp là trọng số lớp kiểm tra bằng val, chưa áp dụng sau eval.",
              "", "![Confusion](figures/confusion_eval.png)", "",
              "## 5. Sáu câu hỏi dẫn dắt", "",
              "1. Adam lr=0.001 đứng đầu lưới optimizer ở seed 1, nhưng chưa vượt nhiễu SGD momentum. Cần lr riêng vì thang cập nhật khác nhau.",
              "2. Dropout 0.1 gần baseline; 0.3 giảm gap nhưng giảm F1. Không coi gap nhỏ là bằng chứng cải thiện.",
              "3. Clipping không sửa dữ liệu hay kiến trúc sai; cặp lr cao khác nhau nhưng ít bước cắt, cần thêm seed trước khi nói nó cứu lr.",
              "4. AMP đo được chậm hơn, bộ nhớ gần bằng FP32. Overhead là giả thuyết chưa có profiling; không mặc định mixed precision nhanh hơn.",
              "5. Zeros giữ đối xứng, ReLU(0) chặn gradient lớp ẩn. He phù hợp ReLU, Xavier cân fan_in/fan_out; mạng nông chưa chứng minh hành vi 30 lớp.",
              "6. Loss không giảm sau 2.000 bước: kiểm tra nhãn/shape/chuẩn hoá; thử học thuộc 20 mẫu; xem gradient từng lớp và thử lr bằng val.", "",
              "## 6. Hạn chế và điều bất ngờ", "",
              "24 thí nghiệm phủ 7 chủ đề; chỉ baseline có 3 seed, phần khác 1 seed. MSE chưa tune lr, AdamW đổi thêm decay, "
              "batch khác số cập nhật. AMP chậm hơn kỳ vọng; dropout mạnh giảm gap nhưng giảm F1; Normal không thua He ở lần đo này. "
              "Cơ chế là giải thích phù hợp, chưa chứng minh nhân quả. BF16 chỉ chạy khi API báo hỗ trợ. "
              "Mỗi exp_id có ảnh 3 ô và JSON; Excel giữ 4 sheet. Không nộp dữ liệu/trọng số."]
    (out / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
