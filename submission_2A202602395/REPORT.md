# Lab Day 1 — Đoàn Quang Thắng — 2A202602395

## 1. Thiết lập

Kaggle, Tesla T4, PyTorch 2.11.0+cu128. CoverType: 464.809 train gốc / 116.203 eval; val phân tầng 20%, seed 42 → 371.847 train / 92.962 val. Chuẩn hoá 10 cột số bằng train; giữ 44 cột nhị phân. Mốc đoán đa số val=0.487597.
M-base 54→256→128→7, 47.879 tham số; CE, SGD momentum 0,9, lr=0.1, batch 512, 20 epoch, He, FP32, không dropout/clip. Train loss đo ở eval mode trên cùng 50.000 mẫu. Mọi số đo và nguồn: Experiments/Seeds/Legend trong experiments.xlsx.

## 2. Kiểm tra ban đầu và độ nhiễu

Logits (B,7), mọi tham số có gradient khác 0. P1 seed 42: loss bước 0=2.377572 so ln(7)=1.945910. Logit He không đồng đều nên loss cao hơn mốc đồng đều. Học thuộc 20 mẫu: loss=0.009247, accuracy=100%, 18 bước.

![P1](figures/p1_overfit20.png)

Baseline 3 seed: val accuracy=0.909705±0.002442; macro-F1=0.854266±0.011894; 2σ=0.023788. Đây là ngưỡng nhiễu tham khảo, không phải kiểm định thống kê.
base-s1: train loss 0.45847→0.21438; val loss 0.46343→0.23648, thấp nhất ở epoch 18. Val loss cuối nhích lên, phù hợp quá khớp nhẹ. Chọn checkpoint bằng val loss; đường loss/gradient đầy đủ ở figures/base-s1.png.

## 3. Kết quả theo chủ đề

### 3.1 loss

**Dự đoán:** MSE trên logits và one-hot khác thang đo CE; cùng lr có thể chưa tối ưu cho MSE. So bằng macro-F1, không so giá trị loss trực tiếp.
**Đo được:** loss-mse=0.72593 (val F1).
loss-mse so base-s1: Δ=-0.11506, vượt 2σ. CE/MSE khác thang gradient; chỉ so bằng F1. MSE chưa chỉnh lr riêng nên chưa tách tác động loss khỏi độ phù hợp lr.

![loss](figures/compare_loss.png)

### 3.2 optimizer

**Dự đoán:** Adam/AdamW có thể hội tụ nhanh hơn nhờ điều chỉnh bước theo từng tham số. Phải thử ít nhất hai lr mỗi bộ trước khi so sánh. AdamW có weight decay 0.01 nên có thêm yếu tố regularization.
**Đo được:** opt-sgd-0.03=0.65777; opt-sgd-0.1=0.75315; opt-adam-0.0003=0.78744; opt-adam-0.001=0.84765; opt-adamw-0.0003=0.78395; opt-adamw-0.001=0.84011 (val F1).
opt-adam-0.001 so base-s1: Δ=+0.00666, chưa vượt 2σ. Mỗi bộ thử ít nhất hai lr. Adam điều chỉnh bước theo moment gradient; AdamW còn thay weight decay=0.01, đã ghi rõ yếu tố kép. Ưu thế Adam chưa vượt nhiễu.

| Bộ / exp_id tốt nhất (seed 1) | lr | val F1 | Δ so SGDM |
|---|---:|---:|---:|
| sgd / opt-sgd-0.1 | 0.1 | 0.75315 | -0.08784 |
| sgd_momentum / lr-sgdm-0.1 | 0.1 | 0.84099 | +0.00000 |
| adam / opt-adam-0.001 | 0.001 | 0.84765 | +0.00666 |
| adamw / opt-adamw-0.001 | 0.001 | 0.84011 | -0.00088 |

![optimizer](figures/compare_optimizer.png)

### 3.3 hparam

**Dự đoán:** Tốc độ học quá thấp hội tụ chậm, quá cao có thể dao động. Batch lớn giảm số cập nhật mỗi epoch và có thể giảm chất lượng sau cùng 20 epoch.
**Đo được:** lr-sgdm-0.01=0.76152; lr-sgdm-0.03=0.82403; lr-sgdm-0.1=0.84099; batch-2048=0.80189 (val F1).
lr-sgdm-0.1 so base-s1: Δ=+0.00000, chưa vượt 2σ. Batch 2048 chỉ có 182 bước/epoch so 727 với batch 512: epoch nhanh hơn nhưng ít cập nhật hơn. lr nhỏ học chậm trong ngân sách 20 epoch.

![hparam](figures/compare_hparam.png)

### 3.4 dropout

**Dự đoán:** Dropout 0.1/0.3 có thể giảm quá khớp, nhưng cũng có thể làm chậm việc học nếu baseline còn thiếu khớp.
**Đo được:** drop-0.1=0.84209; drop-0.3=0.78527 (val F1).
drop-0.1 so base-s1: Δ=+0.00110, chưa vượt 2σ. Dropout thêm nhiễu lúc train. Gap loss nhỏ hơn không đảm bảo F1 tốt hơn; dropout mạnh có thể làm thiếu khớp. Train loss đo khi dropout tắt.
Gap loss val−train: base-s1=0.02210; drop-0.1=0.00977; drop-0.3=0.00357.

![dropout](figures/compare_dropout.png)

### 3.5 clipping

**Dự đoán:** Ngưỡng từ p75 gradient baseline sẽ cắt một phần bước. Ở lr tăng 10 lần, clipping có thể giảm đột biến gradient nhưng không đảm bảo cứu được mọi trường hợp.
**Đo được:** clip-normal=0.84284; highlr-noclip=0.78036; highlr-clip=0.80741 (val F1).
highlr-clip so highlr-noclip: Δ=+0.02705, vượt 2σ. c lấy p75 gradient base-s1; gradient đo trước clip. So cặp cùng lr cao. Ít bước bị cắt nên chưa đủ bằng chứng clipping là nguyên nhân cải thiện.
c=0.614450; tỷ lệ cắt: clip-normal=38.8%; highlr-noclip=0.0%; highlr-clip=0.1%.
Đỉnh norm trước clip: highlr-noclip=9.702; highlr-clip=3.522. Vài bước lớn có thể ảnh hưởng cả quỹ đạo học dù tỷ lệ cắt thấp; chưa chứng minh nhân quả.

![clipping](figures/compare_clipping.png)

### 3.6 amp

**Dự đoán:** FP16 có thể giảm bộ nhớ, chưa chắc nhanh hơn trên mạng nhỏ vì chi phí gọi phép toán/scaler. Chỉ kết luận từ thời gian và bộ nhớ đo được.
**Đo được:** amp-fp16=0.84515; amp-bf16=0.84692 (val F1).
amp-bf16 so base-s1: Δ=+0.00593, chưa vượt 2σ. FP16 unscale trước đo/cắt gradient. Mạng nhỏ và dữ liệu đã trên GPU có thể làm overhead lấn lợi ích tính toán; cần profiling để chứng minh.
Tốc độ so FP32 / bộ nhớ đỉnh: base-s1=1.000× / 163.1 MB; amp-fp16=0.716× / 163.1 MB; amp-bf16=0.828× / 163.1 MB.

![amp](figures/compare_amp.png)

### 3.7 init

**Dự đoán:** Zeros giữ các lớp ẩn ở 0 với ReLU và không phá đối xứng, mạng chỉ học bias đầu ra. Normal std 0.01 làm tín hiệu nhỏ; Xavier và He khác phương sai khởi tạo.
**Đo được:** init-zeros=0.09365; init-normal=0.85182; init-xavier=0.83738 (val F1).
init-normal so base-s1: Δ=+0.01083, chưa vượt 2σ. Zeros/ReLU không phá đối xứng, chỉ bias đầu ra học được. He bù phương sai qua ReLU; Normal/Xavier khác thang tín hiệu. Mạng nông chưa đại diện mạng rất sâu.
Loss bước 0 và std từng Linear có trong Legend; Normal nhỉnh hơn He nhưng chưa vượt nhiễu.

![init](figures/compare_init.png)

## 4. Đánh giá cuối và phân tích lỗi

Chọn base-s2 bằng val F1 cao nhất, checkpoint bằng val loss thấp nhất; ghi selection.json trước eval. Không chỉnh cấu hình sau khi thấy eval.

| exp_id | seed | val F1 | eval F1 | eval accuracy |
|---|---:|---:|---:|---:|
| base-s1 | 1 | 0.840989 | 0.842746 | 0.904340 |
| base-s2 | 2 | 0.863947 | 0.868551 | 0.910192 |

Δ eval F1=+0.025806; val−eval F1 cuối=-0.004604. Chưa đo nhiễu eval nên không khẳng định cải thiện ổn định.
Final cùng cấu hình baseline, chỉ khác seed; đây không phải bằng chứng kỹ thuật mới tốt hơn. Chọn seed theo val có thiên lệch lựa chọn.

| Lớp | Support | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| 0 | 42368 | 0.92405 | 0.88678 | 0.90503 |
| 1 | 56661 | 0.91130 | 0.93710 | 0.92402 |
| 2 | 7151 | 0.90418 | 0.91707 | 0.91058 |
| 3 | 549 | 0.84774 | 0.82149 | 0.83441 |
| 4 | 1899 | 0.79324 | 0.74144 | 0.76647 |
| 5 | 3473 | 0.80860 | 0.82839 | 0.81838 |
| 6 | 4102 | 0.91444 | 0.92760 | 0.92097 |

Lớp khó nhất 4 (F1=0.76647, 1899 mẫu), hay nhầm sang 1 (399 mẫu). Ít mẫu có thể hạn chế học lớp hiếm; lớp này chiếm 1.63% eval, có 491 mẫu bỏ sót và 367 dự đoán dương sai. Nhầm sang lớp 1 chiếm 81.26% số bỏ sót. Lớp 3 ít mẫu hơn nhưng F1 cao hơn, nên số mẫu không giải thích toàn bộ khó khăn. Độ giống đặc trưng chỉ là giả thuyết; hướng tiếp là trọng số lớp kiểm tra bằng val, chưa áp dụng sau eval.

![Confusion](figures/confusion_eval.png)

## 5. Sáu câu hỏi dẫn dắt

1. Adam lr=0.001 đứng đầu lưới optimizer ở seed 1, nhưng chưa vượt nhiễu SGD momentum. Cần lr riêng vì thang cập nhật khác nhau.
2. Dropout 0.1 gần baseline; 0.3 giảm gap nhưng giảm F1. Không coi gap nhỏ là bằng chứng cải thiện.
3. Clipping không sửa dữ liệu hay kiến trúc sai; cặp lr cao khác nhau nhưng ít bước cắt, cần thêm seed trước khi nói nó cứu lr.
4. AMP đo được chậm hơn, bộ nhớ gần bằng FP32. Overhead là giả thuyết chưa có profiling; không mặc định mixed precision nhanh hơn.
5. Zeros giữ đối xứng, ReLU(0) chặn gradient lớp ẩn. He phù hợp ReLU, Xavier cân fan_in/fan_out; mạng nông chưa chứng minh hành vi 30 lớp.
6. Loss không giảm sau 2.000 bước: kiểm tra nhãn/shape/chuẩn hoá; thử học thuộc 20 mẫu; xem gradient từng lớp và thử lr bằng val.

## 6. Hạn chế và điều bất ngờ

24 thí nghiệm phủ 7 chủ đề; chỉ baseline có 3 seed, phần khác 1 seed. MSE chưa tune lr, AdamW đổi thêm decay, batch khác số cập nhật. AMP chậm hơn kỳ vọng; dropout mạnh giảm gap nhưng giảm F1; Normal không thua He ở lần đo này. Cơ chế là giải thích phù hợp, chưa chứng minh nhân quả. BF16 chỉ chạy khi API báo hỗ trợ. Mỗi exp_id có ảnh 3 ô và JSON; Excel giữ 4 sheet. Không nộp dữ liệu/trọng số.
