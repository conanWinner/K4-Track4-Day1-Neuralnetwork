# Báo cáo Lab Day 1 — Đoàn Quang Thắng — 2A202602395

## 1. Thiết lập

Chạy trên Kaggle, GPU Tesla T4, PyTorch 2.11.0+cu128. Forest CoverType: train gốc 464.809, eval 116.203. Validation phân tầng 20%, seed 42: 371.847 train và 92.962 val. Chuẩn hoá 10 cột số chỉ bằng train; giữ 44 cột nhị phân.
Baseline M-base 54→256→128→7, 47.879 tham số; CE, SGD momentum 0,9, lr=0.1, batch 512, 20 epoch, He, không dropout/clip, FP32. Train loss đo ở eval mode trên cùng 50.000 mẫu. Mốc đoán đa số trên val=0.487597. Các thông số này nằm trong bảng Experiments/Legend.

## 2. Kiểm tra ban đầu và độ nhiễu

P1: logits đúng (B,7), 47879 tham số, gradient mọi tham số khác 0. Loss bước 0 seed 42=2.377572, so ln(7)=1.945910. He khởi tạo logit không đồng đều, vì vậy loss cao hơn mốc dự đoán đồng đều. Không sửa trọng số để ép khớp mốc. Học thuộc 20 mẫu: loss=0.009247, accuracy=100.0%, sau 18 bước. Số đo P1 nằm ở Legend và results/p1_health.json.

![P1](figures/p1_overfit20.png)

Baseline base-s1/s2/s3: val accuracy=0.909705 ± 0.002442; val macro-F1=0.854266 ± 0.011894. Ngưỡng tham khảo 2σ=0.023788. Ba seed chỉ là ước lượng thô; vượt 2σ không phải kiểm định ý nghĩa thống kê.

## 3. Kết quả theo chủ đề

### 3.1 loss

**Dự đoán trước:** MSE trên logits và one-hot khác thang đo CE; cùng lr có thể chưa tối ưu cho MSE. So bằng macro-F1, không so giá trị loss trực tiếp.

| exp_id | val F1 | Δ F1 so đối chứng | best epoch | s/epoch |
|---|---:|---:|---:|---:|
| loss-mse | 0.72593 | -0.11506 | 20 | 1.19 |

loss-mse: val F1=0.7259, Δ so base-s1=-0.1151, 2σ=0.0238. Độ lớn chênh lệch vượt ngưỡng nhiễu tham khảo.

CE dùng logit và nhãn lớp. MSE dùng trung bình sai số bình phương trên 7 logit so với one-hot, vì vậy thay đổi cả thang loss và gradient. Không so giá trị loss CE với MSE; lr của MSE chưa được chỉnh riêng là hạn chế.

Ảnh đối chiếu: [compare_loss.png](figures/compare_loss.png).

### 3.2 optimizer

**Dự đoán trước:** Adam/AdamW có thể hội tụ nhanh hơn nhờ điều chỉnh bước theo từng tham số. Phải thử ít nhất hai lr mỗi bộ trước khi so sánh. AdamW có weight decay 0.01 nên có thêm yếu tố regularization.

| exp_id | val F1 | Δ F1 so đối chứng | best epoch | s/epoch |
|---|---:|---:|---:|---:|
| opt-adam-0.0003 | 0.78744 | -0.05354 | 20 | 1.26 |
| opt-sgd-0.03 | 0.65777 | -0.18322 | 19 | 1.13 |
| opt-sgd-0.1 | 0.75315 | -0.08784 | 18 | 1.11 |
| opt-adam-0.001 | 0.84765 | +0.00666 | 20 | 1.27 |
| opt-adamw-0.001 | 0.84011 | -0.00088 | 18 | 1.28 |
| opt-adamw-0.0003 | 0.78395 | -0.05704 | 20 | 1.28 |

opt-adam-0.001: val F1=0.8476, Δ so base-s1=+0.0067, 2σ=0.0238. Chênh lệch chưa vượt nhiễu tham khảo.

Momentum tích luỹ hướng gradient. Adam điều chỉnh bước theo các moment của gradient. AdamW tách weight decay khỏi gradient. Kết quả trong lưới lr này không chứng minh bộ tối ưu luôn tốt hơn với mọi lr. AdamW còn thay weight decay nên chưa tách riêng được tác động này.
Trong lưới lr đã thử, sgd tốt nhất: `opt-sgd-0.1`, lr=0.1, F1=0.75315.
Trong lưới lr đã thử, sgd_momentum tốt nhất: `lr-sgdm-0.1`, lr=0.1, F1=0.84099.
Trong lưới lr đã thử, adam tốt nhất: `opt-adam-0.001`, lr=0.001, F1=0.84765.
Trong lưới lr đã thử, adamw tốt nhất: `opt-adamw-0.001`, lr=0.001, F1=0.84011.

Ảnh đối chiếu: [compare_optimizer.png](figures/compare_optimizer.png).

### 3.3 hparam

**Dự đoán trước:** Tốc độ học quá thấp hội tụ chậm, quá cao có thể dao động. Batch lớn giảm số cập nhật mỗi epoch và có thể giảm chất lượng sau cùng 20 epoch.

| exp_id | val F1 | Δ F1 so đối chứng | best epoch | s/epoch |
|---|---:|---:|---:|---:|
| lr-sgdm-0.1 | 0.84099 | +0.00000 | 18 | 1.15 |
| lr-sgdm-0.03 | 0.82403 | -0.01696 | 18 | 1.15 |
| batch-2048 | 0.80189 | -0.03910 | 20 | 0.31 |
| lr-sgdm-0.01 | 0.76152 | -0.07947 | 20 | 1.14 |

lr-sgdm-0.1: val F1=0.8410, Δ so base-s1=+0.0000, 2σ=0.0238. Chênh lệch chưa vượt nhiễu tham khảo.

Batch 2048 có 182 bước/epoch, batch 512 có 727 bước/epoch. Cùng 20 epoch không có nghĩa cùng số cập nhật, nên có thể học chậm hơn dù epoch nhanh hơn. Các lần chọn lr giữ các yếu tố khác cố định.

Ảnh đối chiếu: [compare_hparam.png](figures/compare_hparam.png).

### 3.4 dropout

**Dự đoán trước:** Dropout 0.1/0.3 có thể giảm quá khớp, nhưng cũng có thể làm chậm việc học nếu baseline còn thiếu khớp.

| exp_id | val F1 | Δ F1 so đối chứng | best epoch | s/epoch |
|---|---:|---:|---:|---:|
| drop-0.3 | 0.78527 | -0.05572 | 20 | 1.24 |
| drop-0.1 | 0.84209 | +0.00110 | 20 | 1.22 |

drop-0.1: val F1=0.8421, Δ so base-s1=+0.0011, 2σ=0.0238. Chênh lệch chưa vượt nhiễu tham khảo.

Dropout tắt ngẫu nhiên nơ-ron lúc train, thêm nhiễu và hạn chế phụ thuộc vào một vài nơ-ron. Train loss ở đây đo với dropout tắt. Nếu mô hình chưa quá khớp, dropout có thể làm thiếu khớp hơn.
`base-s1`: gap loss cuối val−train=0.02210.
`drop-0.3`: gap loss cuối val−train=0.00357.
`drop-0.1`: gap loss cuối val−train=0.00977.

Ảnh đối chiếu: [compare_dropout.png](figures/compare_dropout.png).

### 3.5 clipping

**Dự đoán trước:** Ngưỡng từ p75 gradient baseline sẽ cắt một phần bước. Ở lr tăng 10 lần, clipping có thể giảm đột biến gradient nhưng không đảm bảo cứu được mọi trường hợp.

| exp_id | val F1 | Δ F1 so đối chứng | best epoch | s/epoch |
|---|---:|---:|---:|---:|
| highlr-clip | 0.80741 | +0.02705 | 19 | 1.36 |
| highlr-noclip | 0.78036 | -0.06063 | 19 | 1.14 |
| clip-normal | 0.84284 | +0.00185 | 18 | 1.34 |

clip-normal: val F1=0.8428, Δ so base-s1=+0.0019, 2σ=0.0238. Chênh lệch chưa vượt nhiễu tham khảo.

Clipping nhân gradient với min(1,c/norm), giảm bước cập nhật lớn. Ngưỡng c lấy p75 gradient baseline. Cần so highlr-clip với highlr-noclip ở cùng lr, và kiểm tra clip_fraction để biết kỹ thuật thực sự hoạt động.
`highlr-clip`: clip_norm=0.6144502460956573, tỉ lệ bước cắt trung bình=0.1%, diverged=False.
`highlr-noclip`: clip_norm=None, tỉ lệ bước cắt trung bình=0.0%, diverged=False.
`clip-normal`: clip_norm=0.6144502460956573, tỉ lệ bước cắt trung bình=38.8%, diverged=False.

Ảnh đối chiếu: [compare_clipping.png](figures/compare_clipping.png).

### 3.6 amp

**Dự đoán trước:** FP16 có thể giảm bộ nhớ, chưa chắc nhanh hơn trên mạng nhỏ vì chi phí gọi phép toán/scaler. Chỉ kết luận từ thời gian và bộ nhớ đo được.

| exp_id | val F1 | Δ F1 so đối chứng | best epoch | s/epoch |
|---|---:|---:|---:|---:|
| amp-bf16 | 0.84692 | +0.00593 | 18 | 1.37 |
| amp-fp16 | 0.84515 | +0.00416 | 20 | 1.62 |

amp-bf16: val F1=0.8469, Δ so base-s1=+0.0059, 2σ=0.0238. Chênh lệch chưa vượt nhiễu tham khảo.

FP16 có khoảng biểu diễn hẹp nên cần loss scaling; gradient được unscale trước khi đo/cắt. BF16 có khoảng biểu diễn rộng hơn và thường không cần scaler. Mạng nhỏ còn chịu chi phí gọi phép toán và đồng bộ, nên không mặc định mixed precision nhanh hơn.
`base-s1`: peak memory=163.1 MB, tốc độ tương đối FP32=1.000×.
`amp-bf16`: peak memory=163.1 MB, tốc độ tương đối FP32=0.845×.
`amp-fp16`: peak memory=163.1 MB, tốc độ tương đối FP32=0.717×.

Ảnh đối chiếu: [compare_amp.png](figures/compare_amp.png).

### 3.7 init

**Dự đoán trước:** Zeros giữ các lớp ẩn ở 0 với ReLU và không phá đối xứng, mạng chỉ học bias đầu ra. Normal std 0.01 làm tín hiệu nhỏ; Xavier và He khác phương sai khởi tạo.

| exp_id | val F1 | Δ F1 so đối chứng | best epoch | s/epoch |
|---|---:|---:|---:|---:|
| init-xavier | 0.83738 | -0.00361 | 17 | 1.16 |
| init-zeros | 0.09365 | -0.74734 | 10 | 1.15 |
| init-normal | 0.85182 | +0.01083 | 20 | 1.13 |

init-normal: val F1=0.8518, Δ so base-s1=+0.0108, 2σ=0.0238. Chênh lệch chưa vượt nhiễu tham khảo.

Zeros với ReLU(0) làm các lớp ẩn không nhận gradient hữu ích; bias đầu ra vẫn có thể học tần suất lớp. He dùng Var=2/fan_in cho ReLU; Xavier dùng Var=2/(fan_in+fan_out). Mạng này chỉ có hai lớp ẩn nên chưa chứng minh hiện tượng ở mạng rất sâu.
`base-s1`: loss bước 0=2.26906, std sau Linear=[0.67091, 0.64918, 0.58843]. He đối chứng dùng base-s1.
`init-xavier`: loss bước 0=2.02218, std sau Linear=[0.28001, 0.22123, 0.19526]. He đối chứng dùng base-s1.
`init-zeros`: loss bước 0=1.94591, std sau Linear=[0.0, 0.0, 0.0]. He đối chứng dùng base-s1.
`init-normal`: loss bước 0=1.94600, std sau Linear=[0.03486, 0.00382, 0.00028]. He đối chứng dùng base-s1.

Ảnh đối chiếu: [compare_init.png](figures/compare_init.png).

## 4. Đánh giá cuối trên eval

Chọn `base-s2` bằng val macro-F1 cao nhất trong các lần chạy hoàn tất; mỗi lần dùng epoch có val loss thấp nhất. Chốt lựa chọn trong results/selection.json trước khi dự đoán eval. Không thay cấu hình sau khi thấy điểm eval.

| Cấu hình | Seed | val macro-F1 | eval macro-F1 | eval accuracy |
|---|---:|---:|---:|---:|
| base-s1 | 1 | 0.840989 | 0.842746 | 0.904340 |
| base-s2 | 2 | 0.863947 | 0.868551 | 0.910192 |

Δ eval F1=+0.025806. Chỉ đo eval một seed cho mỗi cấu hình, chưa có độ nhiễu eval nên chưa khẳng định chênh lệch này vượt nhiễu eval. Val−eval F1 cấu hình cuối=-0.004604.

Cấu hình cuối có cùng thiết lập với baseline, chỉ khác seed. Không coi chênh lệch eval giữa seed 1 và seed được chọn là bằng chứng kỹ thuật mới cải thiện mô hình. Chọn seed tốt nhất theo val còn có thể gây thiên lệch lựa chọn.

### 4.1 Phân tích lỗi

| Lớp | Support | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| 0 | 42368 | 0.92405 | 0.88678 | 0.90503 |
| 1 | 56661 | 0.91130 | 0.93710 | 0.92402 |
| 2 | 7151 | 0.90418 | 0.91707 | 0.91058 |
| 3 | 549 | 0.84774 | 0.82149 | 0.83441 |
| 4 | 1899 | 0.79324 | 0.74144 | 0.76647 |
| 5 | 3473 | 0.80860 | 0.82839 | 0.81838 |
| 6 | 4102 | 0.91444 | 0.92760 | 0.92097 |

Lớp khó nhất=4, F1=0.76647, support=1899. Trong lỗi của lớp này, nhầm sang lớp 1 nhiều nhất (399 mẫu). Mất cân bằng có thể làm giảm cơ hội học lớp hiếm; độ giống nhau của đặc trưng là giả thuyết cần kiểm tra, chưa được chứng minh chỉ bằng ma trận nhầm lẫn. Hướng thử tiếp: trọng số lớp trên train và kiểm tra bằng val, chưa áp dụng sau eval.

![Ma trận nhầm lẫn](figures/confusion_eval.png)

## 5. Câu hỏi dẫn dắt

1. Bộ tối ưu tốt nhất trong lưới đã thử được xác định ở mục 3.2. So ở một lr chung sẽ trộn chất lượng bộ tối ưu với độ phù hợp lr; lưới hiện tại còn nhỏ.
2. Mục 3.4 cho biết dropout giúp hay hại theo số đo và gap loss. Khi chưa quá khớp, thêm nhiễu có thể làm học chậm. Không coi dropout là cải thiện mặc định.
3. Mục 3.5 so cặp cùng lr cao và tỉ lệ bước cắt. Clipping giới hạn gradient, không sửa nhãn sai hay kiến trúc sai và không đảm bảo cứu lr quá cao.
4. Mục 3.6 so thời gian, bộ nhớ và F1. Chỉ gọi nhanh hơn khi tỉ số thời gian >1; FP16 thêm chi phí scaler và mạng nhỏ có thể bị chi phối bởi overhead.
5. Zeros không phá đối xứng, ReLU tại 0 khiến hidden gradient không hữu ích. He bù mất phương sai qua ReLU; Xavier cân fan_in/fan_out. Kết quả ở mạng nông chưa đại diện cho 30 lớp.
6. Nếu loss không giảm sau 2.000 bước: (a) kiểm tra nhãn, shape và chuẩn hoá; (b) thử học thuộc 20 mẫu để kiểm tra vòng cập nhật; (c) xem gradient từng lớp và thử lr trên val. Các kiểm tra này tách vấn đề dữ liệu, vòng học và độ lớn cập nhật.

## 6. Hạn chế và điều bất ngờ

Chỉ baseline có 3 seed; các kỹ thuật khác 1 seed. Ngưỡng 2σ chỉ tham khảo, chưa là kiểm định thống kê. MSE chưa chỉnh lr riêng. AdamW đổi thêm weight decay. Batch khác nhau có số bước khác nhau. BF16 chỉ chạy nếu phần cứng hỗ trợ. Best epoch chọn bằng loss, cấu hình chọn bằng F1. Không tinh chỉnh cấu hình sau eval. Các cơ chế ở mục 3 là giải thích phù hợp về mặt lý thuyết, chưa chứng minh quan hệ nhân quả từ một seed.

## 7. Phụ lục

Đã chạy 24 thí nghiệm. Bảng experiments.xlsx giữ 4 sheet của mẫu. Mỗi exp_id có một ảnh riêng và JSON lịch sử; mỗi chủ đề có ảnh so sánh. predictions_eval.csv và eval_result.json được chấm bằng scripts/evaluate.py. Toàn bộ code ở code/. Không nộp dữ liệu hay trọng số mô hình.
