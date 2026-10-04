"""Dự đoán được ghi trước khi chạy thí nghiệm; dùng chung cho kế hoạch và báo cáo."""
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
