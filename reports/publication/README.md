# Kết quả tổng hợp công khai

Cập nhật22/11/2026: [README chính](../../README.md) trình bày luồng nhận diện tám lớp **C3 S1T1: RF-DETR NB2 seed2026 + B0 nodule** cùng bảng so sánh B0, C0, A1, C1, FT2, C2 và NB2.

Kết luận mới nhất đã đánh giá đầy đủ: **INFERENCE_GAIN_BUT_SYSTEM_TRADEOFF**. Các mục tiêu tổng tốt hơn hai mốc C2, nhưng guard papule và sẹo phì đại còn trượt. Chưa triển khai C3; không có kết quả run chưa chấm xong trong bảng mới.

- [metrics.json](metrics.json), khóa `latest_completed_ai`: số liệu đầy đủ, TP/FP/FN, từng lớp, giao thức và nguồn báo cáo/hash. Các khóa còn lại giữ kết quả lịch sử.
- [Ma trận lịch sử](confusion_matrices.json): thuộc các vòng cũ, không phải ma trận của C3 S1T1.
- [Manifest artifact lịch sử](artifact_manifest.json): hash và phạm vi các bảng/hình cũ; file metrics được cập nhật hash sau khi bổ sung thống kê mới.
- [Model card selfie_v1 lịch sử](MODEL_CARD_selfie_v1.md): cấu hình trước đây, không đại diện cho C3 S1T1.

Chỉ công bố thống kê tổng hợp và hash. Ảnh, crop, nhãn/dự đoán từng ảnh, ID ảnh/người, tọa độ tổn thương, weights và đường dẫn máy cá nhân được giữ riêng. VAL40 là dữ liệu phát triển đã dùng nhiều lần; VAL38 không độc lập và chưa có xác nhận mới trên selfie có nhãn chuyên gia.
