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


def write_report(out_dir, results, noise, selected, baseline_eval, final_eval, health,
                 environment, skipped, plan):
    out=Path(out_dir)
    base=next(r for r in results if r["cfg"]["exp_id"]=="base-s1")
    c=base["cfg"]
    threshold=2*noise["val_macro_f1"]["std"]
    lines=["# Báo cáo Lab Day 1 — Đoàn Quang Thắng — 2A202602395", "", "## 1. Thiết lập", "",
      f"Chạy trên Kaggle, GPU {environment['gpu']}, PyTorch {environment['torch']}. "
      "Forest CoverType: train gốc 464.809, eval 116.203. Validation phân tầng 20%, seed 42: "
      "371.847 train và 92.962 val. Chuẩn hoá 10 cột số chỉ bằng train; giữ 44 cột nhị phân.",
      f"Baseline M-base 54→256→128→7, 47.879 tham số; CE, SGD momentum 0,9, lr={c['lr']}, "
      "batch 512, 20 epoch, He, không dropout/clip, FP32. Train loss đo ở eval mode trên cùng 50.000 mẫu. "
      f"Mốc đoán đa số trên val={environment['majority_val_acc']:.6f}. Các thông số này nằm trong bảng Experiments/Legend.",
      "", "## 2. Kiểm tra ban đầu và độ nhiễu", "",
      f"P1: logits đúng (B,7), {health['num_params']} tham số, gradient mọi tham số khác 0. "
      f"Loss bước 0 seed 42={health['step0_val_loss']:.6f}, so ln(7)={health['ln7']:.6f}. "
      "He khởi tạo logit không đồng đều, vì vậy loss cao hơn mốc dự đoán đồng đều. Không sửa trọng số để ép khớp mốc. "
      f"Học thuộc 20 mẫu: loss={health['overfit_loss']:.6f}, accuracy={health['overfit_accuracy']:.1%}, "
      f"sau {health['overfit_steps']} bước. Số đo P1 nằm ở Legend và results/p1_health.json.",
      "", "![P1](figures/p1_overfit20.png)", "",
      f"Baseline base-s1/s2/s3: val accuracy={noise['val_acc']['mean']:.6f} ± {noise['val_acc']['std']:.6f}; "
      f"val macro-F1={noise['val_macro_f1']['mean']:.6f} ± {noise['val_macro_f1']['std']:.6f}. "
      f"Ngưỡng tham khảo 2σ={threshold:.6f}. Ba seed chỉ là ước lượng thô; vượt 2σ không phải kiểm định ý nghĩa thống kê.",
      "", "## 3. Kết quả theo chủ đề", ""]
    lookup={r["cfg"]["exp_id"]:r for r in results}
    predictions={p["cfg"]["exp_id"]:p for p in plan}
    for number,group in enumerate(("loss","optimizer","hparam","dropout","clipping","amp","init"),1):
        members=[r for r in results if r["cfg"]["group"]==group]
        lines.extend([f"### 3.{number} {group}","",f"**Dự đoán trước:** {HYPOTHESES[group]}","",
                      "| exp_id | val F1 | Δ F1 so đối chứng | best epoch | s/epoch |",
                      "|---|---:|---:|---:|---:|"])
        for r in members:
            rid=r["cfg"]["exp_id"]; s=r["summary"]
            reference=lookup.get(predictions[rid]["reference"],base)
            delta=s["val_macro_f1"]-reference["summary"]["val_macro_f1"]
            elapsed=s["time_per_epoch_s"]
            lines.append(f"| {rid} | {s['val_macro_f1']:.5f} | {delta:+.5f} | {s['best_epoch']} | "
                         +(f"{elapsed:.2f}" if elapsed is not None else "n/a")+" |")
        lines.extend(["",group_comments(results,noise)[group],"",MECHANISMS[group]])
        if group=="optimizer":
            for opt in ("sgd","sgd_momentum","adam","adamw"):
                candidates=[r for r in results if r["cfg"]["optimizer"]==opt and
                            r["cfg"]["group"] in ("baseline","optimizer","hparam") and r["cfg"]["batch"]==512 and r["cfg"]["seed"]==1]
                best=max(candidates,key=lambda r:r["summary"]["val_macro_f1"])
                lines.append(f"Trong lưới lr đã thử, {opt} tốt nhất: `{best['cfg']['exp_id']}`, "
                             f"lr={best['cfg']['lr']}, F1={best['summary']['val_macro_f1']:.5f}.")
        if group=="dropout":
            for r in [base]+members:
                s=r["summary"]
                if s["final_train_loss"] is not None:
                    lines.append(f"`{r['cfg']['exp_id']}`: gap loss cuối val−train="
                                 f"{s['final_val_loss']-s['final_train_loss']:.5f}.")
        if group=="clipping":
            for r in members:
                h=r["history"]
                fraction=float(np.mean(h["clip_fraction"])) if h["epoch"] else 0
                lines.append(f"`{r['cfg']['exp_id']}`: clip_norm={r['cfg']['clip_norm']}, "
                             f"tỉ lệ bước cắt trung bình={fraction:.1%}, diverged={r['summary']['diverged']}.")
        if group=="amp":
            for r in [base]+members:
                s=r["summary"]
                if s["time_per_epoch_s"] is not None:
                    speed=base["summary"]["time_per_epoch_s"]/s["time_per_epoch_s"]
                    lines.append(f"`{r['cfg']['exp_id']}`: peak memory={s['peak_mem_MB']:.1f} MB, "
                                 f"tốc độ tương đối FP32={speed:.3f}×.")
            lines += [x['reason'] for x in skipped]
        if group=="init":
            for r in [base]+members:
                s=r["summary"]
                lines.append(f"`{r['cfg']['exp_id']}`: loss bước 0={s['step0_loss']:.5f}, "
                             f"std sau Linear={[round(x,5) for x in s['activation_std']]}. "
                             "He đối chứng dùng base-s1.")
        lines.extend(["",f"Ảnh đối chiếu: [compare_{group}.png](figures/compare_{group}.png).",""])
    rid=selected["cfg"]["exp_id"]
    improvement=final_eval["macro_f1"]-baseline_eval["macro_f1"]
    same_baseline = all(selected["cfg"][k] == base["cfg"][k] for k in
                        ("loss","optimizer","lr","weight_decay","batch","epochs","hidden","dropout","clip_norm","precision","init"))
    lines += ["## 4. Đánh giá cuối trên eval", "",
              f"Chọn `{rid}` bằng val macro-F1 cao nhất trong các lần chạy hoàn tất; "
              "mỗi lần dùng epoch có val loss thấp nhất. Chốt lựa chọn trong results/selection.json trước khi dự đoán eval. "
              "Không thay cấu hình sau khi thấy điểm eval.","",
              "| Cấu hình | Seed | val macro-F1 | eval macro-F1 | eval accuracy |",
              "|---|---:|---:|---:|---:|"]
    for r,e in ((base,baseline_eval),(selected,final_eval)):
        lines.append(f"| {r['cfg']['exp_id']} | {r['cfg']['seed']} | {r['summary']['val_macro_f1']:.6f} | "
                     f"{e['macro_f1']:.6f} | {e['accuracy']:.6f} |")
    lines += ["",f"Δ eval F1={improvement:+.6f}. Chỉ đo eval một seed cho mỗi cấu hình, "
              "chưa có độ nhiễu eval nên chưa khẳng định chênh lệch này vượt nhiễu eval. "
              f"Val−eval F1 cấu hình cuối={selected['summary']['val_macro_f1']-final_eval['macro_f1']:+.6f}.","",
              ("Cấu hình cuối có cùng thiết lập với baseline, chỉ khác seed. Không coi chênh lệch eval giữa seed 1 và seed được chọn là bằng chứng kỹ thuật mới cải thiện mô hình. Chọn seed tốt nhất theo val còn có thể gây thiên lệch lựa chọn."
               if same_baseline else "Thiết lập cuối khác baseline; chỉ một seed nên chưa xác định độ ổn định của cải thiện."), "",
              "### 4.1 Phân tích lỗi", "", "| Lớp | Support | Precision | Recall | F1 |",
              "|---|---:|---:|---:|---:|"]
    for item in final_eval["per_class"]:
        lines.append(f"| {item['cls']} | {item['support']} | {item['precision']:.5f} | {item['recall']:.5f} | {item['f1']:.5f} |")
    weakest=min(final_eval["per_class"],key=lambda x:x["f1"])
    cm=np.array(final_eval["confusion_matrix"])
    row=cm[weakest["cls"]].copy();row[weakest["cls"]]=0
    lines += ["",f"Lớp khó nhất={weakest['cls']}, F1={weakest['f1']:.5f}, support={weakest['support']}. "
              f"Trong lỗi của lớp này, nhầm sang lớp {int(row.argmax())} nhiều nhất ({int(row.max())} mẫu). "
              "Mất cân bằng có thể làm giảm cơ hội học lớp hiếm; độ giống nhau của đặc trưng là giả thuyết cần kiểm tra, "
              "chưa được chứng minh chỉ bằng ma trận nhầm lẫn. Hướng thử tiếp: trọng số lớp trên train và kiểm tra bằng val, chưa áp dụng sau eval.",
              "", "![Ma trận nhầm lẫn](figures/confusion_eval.png)","",
              "## 5. Câu hỏi dẫn dắt", "",
              "1. Bộ tối ưu tốt nhất trong lưới đã thử được xác định ở mục 3.2. So ở một lr chung sẽ trộn chất lượng bộ tối ưu với độ phù hợp lr; lưới hiện tại còn nhỏ.",
              "2. Mục 3.4 cho biết dropout giúp hay hại theo số đo và gap loss. Khi chưa quá khớp, thêm nhiễu có thể làm học chậm. Không coi dropout là cải thiện mặc định.",
              "3. Mục 3.5 so cặp cùng lr cao và tỉ lệ bước cắt. Clipping giới hạn gradient, không sửa nhãn sai hay kiến trúc sai và không đảm bảo cứu lr quá cao.",
              "4. Mục 3.6 so thời gian, bộ nhớ và F1. Chỉ gọi nhanh hơn khi tỉ số thời gian >1; FP16 thêm chi phí scaler và mạng nhỏ có thể bị chi phối bởi overhead.",
              "5. Zeros không phá đối xứng, ReLU tại 0 khiến hidden gradient không hữu ích. He bù mất phương sai qua ReLU; Xavier cân fan_in/fan_out. Kết quả ở mạng nông chưa đại diện cho 30 lớp.",
              "6. Nếu loss không giảm sau 2.000 bước: (a) kiểm tra nhãn, shape và chuẩn hoá; (b) thử học thuộc 20 mẫu để kiểm tra vòng cập nhật; (c) xem gradient từng lớp và thử lr trên val. Các kiểm tra này tách vấn đề dữ liệu, vòng học và độ lớn cập nhật.",
              "", "## 6. Hạn chế và điều bất ngờ", "",
              "Chỉ baseline có 3 seed; các kỹ thuật khác 1 seed. Ngưỡng 2σ chỉ tham khảo, chưa là kiểm định thống kê. "
              "MSE chưa chỉnh lr riêng. AdamW đổi thêm weight decay. Batch khác nhau có số bước khác nhau. "
              "BF16 chỉ chạy nếu phần cứng hỗ trợ. Best epoch chọn bằng loss, cấu hình chọn bằng F1. "
              "Không tinh chỉnh cấu hình sau eval. Các cơ chế ở mục 3 là giải thích phù hợp về mặt lý thuyết, chưa chứng minh quan hệ nhân quả từ một seed.",
              "", "## 7. Phụ lục", "",
              f"Đã chạy {len(results)} thí nghiệm. Bảng experiments.xlsx giữ 4 sheet của mẫu. "
              "Mỗi exp_id có một ảnh riêng và JSON lịch sử; mỗi chủ đề có ảnh so sánh. "
              "predictions_eval.csv và eval_result.json được chấm bằng scripts/evaluate.py. Toàn bộ code ở code/. "
              "Không nộp dữ liệu hay trọng số mô hình."]
    (out/"REPORT.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
