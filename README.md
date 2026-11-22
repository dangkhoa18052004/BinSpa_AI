<div align="center">

# BinSpa AI

### Nhận diện 8 loại tổn thương da trên ảnh khuôn mặt

**RF-DETR Small (NB2) + YOLO26s (B0) · Toàn ảnh và crop ngữ cảnh · C3 S1T1**

[Số liệu tổng hợp](reports/publication/metrics.json) · [Phạm vi công bố](reports/publication/README.md)

</div>

**Cập nhật 22/11/2026.** Cấu hình nghiên cứu mới nhất đã đánh giá đầy đủ là **C3 S1T1, RF-DETR seed2026**. README chỉ sử dụng kết quả đã chấm xong; các run chưa hoàn tất đánh giá không nằm trong bảng.

**Kết luận: `INFERENCE_GAIN_BUT_SYSTEM_TRADEOFF`.** Các mục tiêu tổng recall, tiny recall, precision, FP/ảnh và AP50–95 đều đạt so hai mốc C2 đã khóa. Guard papule và sẹo phì đại vẫn còn trượt. C3 là kết quả nghiên cứu phát triển, chưa được triển khai thay cấu hình hiện có.

## Luồng AI mới

Detector dự đoán trực tiếp box và lớp tổn thương. C3 kết hợp hai detector: **RF-DETR NB2 phụ trách bảy lớp; B0 chỉ phụ trách nốt mụn (`nodule`)**. Mỗi detector chạy toàn ảnh và các cửa sổ ngữ cảnh; kết quả được đưa về tọa độ ảnh gốc trước khi ghép.

```mermaid
flowchart TD
    A["Ảnh khuôn mặt đọc được"] --> B["Toàn ảnh + cửa sổ 1920 px<br/>Chồng lấn 25%, resize cạnh dài 1280"]
    B --> C["RF-DETR Small NB2<br/>Bảy lớp ngoài nodule"]
    B --> D["YOLO26s B0<br/>Chỉ giữ nodule"]
    C --> E["Đưa box về tọa độ ảnh gốc<br/>Ghép đúng nguồn theo lớp"]
    D --> E
    E --> F["NMS theo lớp, IoU 0.70"]
    F --> G["S1: quota B0 / NB2 = 63 / 437<br/>Chuyển suất còn thừa, tổng tối đa 500 box"]
    G --> H["T1: ngưỡng riêng từng lớp"]
    H --> I["Box, tên loại tổn thương và điểm mô hình"]
```

**S1** chọn từ toàn bộ tập sau NMS, giữ nguyên score và cách xử lý ties; không áp cap2000 chung trước quota. Quota không bảo đảm giữ mọi tổn thương trên dữ liệu mới.

**T1** là phương pháp fit ngưỡng: giữ ngưỡng nodule theo C2 historical của từng fold, fit bảy ngưỡng còn lại theo objective, ràng buộc và ngân sách search cố định. Các ngưỡng trong thí nghiệm cross-fit chưa phải một bộ ngưỡng sản phẩm mới đã phát hành. API/giao diện cần được đối chiếu riêng với model thực sự đang nạp.

## Kết quả mới nhất: C3 S1T1

Trên **40 ảnh validation, 4.491 tổn thương**, ghép kết quả held của tám fold:

| Chỉ số | Kết quả |
|---|---:|
| TP / FP / FN | **2.022 / 2.215 / 2.469** |
| Recall | **45,02%** |
| Tiny recall | **34,92%** |
| Precision | **47,72%** |
| FP/ảnh | **55,375** |
| AP50–95 @500 | **0,1335** |
| Macro-F1 | **0,4554** |
| Fold tìm được điểm feasible trên phần fit | **8/8** |

So **C2 historical**, recall tăng **1,34 điểm phần trăm**, tiny recall tăng **3,16 điểm**, precision tăng **1,75 điểm** và FP/ảnh giảm **2,275**. So **C2 cùng S1T1**, recall tăng **1,49 điểm**, tiny recall tăng **2,69 điểm** và FP/ảnh giảm **2,225**.

### Kết quả từng lớp

| Nhãn | Loại tổn thương | Nguồn dự đoán | TP / GT | FP | Recall | Precision |
|---|---|---|---:|---:|---:|---:|
| `closed_comedo` | Mụn đầu trắng | RF-DETR NB2 | 294 / 776 | 447 | 37.89% | 39.68% |
| `open_comedo` | Mụn đầu đen | RF-DETR NB2 | 225 / 511 | 198 | 44.03% | 53.19% |
| `papule` | Sẩn viêm | RF-DETR NB2 | 472 / 899 | 549 | 52.50% | 46.23% |
| `pustule` | Mụn mủ | RF-DETR NB2 | 81 / 196 | 71 | 41.33% | 53.29% |
| `nodule` | Nốt mụn | B0 | 17 / 32 | 18 | 53.12% | 48.57% |
| `melasma` | Nám | RF-DETR NB2 | 384 / 714 | 319 | 53.78% | 54.62% |
| `atrophic_scar` | Sẹo lõm | RF-DETR NB2 | 511 / 1233 | 544 | 41.44% | 48.44% |
| `hypertrophic_scar` | Sẹo phì đại | RF-DETR NB2 | 38 / 130 | 69 | 29.23% | 35.51% |

### Những điều kiện còn chưa đạt

- **Papule:** C3 đạt 472/899 TP; C2 cùng S1T1 đạt 490/899. Recall giảm 18/899 = **0,020022246941**, lớn hơn mức giảm tối đa 0,02. Guard vẫn **FAIL**, dù rất sát ngưỡng. So C2 historical 493 TP, guard này cũng trượt.
- **Sẹo phì đại:** C3 có 38 TP, thấp hơn 39 TP của C2 cùng S1T1; guard TP không giảm **FAIL**. So C2 historical 38 TP thì guard này đạt.
- **Nodule:** C3 và cả hai mốc C2 đều có 17 TP / 18 FP trong phép so tương ứng. Đây là kết quả đã đo trên VAL40, không suy ra từ việc giữ nguyên weights B0.

Các mục tiêu tổng tốt hơn không thay thế guard từng lớp. Feasible trên phần fit cũng không bảo đảm mọi guard được giữ trên ảnh held. Vì vậy kết luận vẫn là **cải thiện tổng kèm đánh đổi**, chưa phải PASS hoặc đủ điều kiện triển khai.

## Bảng so sánh các model và hệ thống đã hoàn tất

Cùng **VAL40, 4.491 GT**, dùng các kết quả merged-held với phương pháp ngưỡng của từng thí nghiệm. Các dòng khác cả model, dữ liệu/recipe, routing và chính sách ngưỡng; bảng so sánh toàn hệ thống, không tách riêng tác động của kiến trúc hoặc seed.

| Hệ thống | Recall ↑ | Tiny recall ↑ | Precision ↑ | FP/ảnh ↓ | AP50–95 ↑ | Macro-F1 ↑ |
|---|---:|---:|---:|---:|---:|---:|
| B0 | 39.63% | 27.00% | 40.83% | 64.500 | 0.1138 | 0.3965 |
| C0 seed42 | 40.90% | 28.61% | 42.87% | 61.200 | 0.1196 | 0.4022 |
| A1 seed42 | 41.06% | 29.28% | 42.05% | 63.525 | 0.1225 | 0.3871 |
| C1: NB1 + B0 | 41.95% | 30.76% | 43.46% | 61.275 | 0.1206 | 0.4187 |
| FT2 | 43.38% | 31.23% | 45.87% | 57.475 | 0.1224 | 0.4157 |
| C2 historical: FT2 + B0 | 43.69% | 31.77% | 45.97% | 57.650 | 0.1268 | 0.4301 |
| NB2: RF-DETR đơn | 44.64% | 33.31% | 47.42% | 55.575 | 0.1309 | 0.4352 |
| NB2 + B0 hai lớp | 44.69% | 32.71% | 47.82% | 54.750 | 0.1250 | 0.4412 |
| C3 trước S1T1 | 44.40% | 32.71% | 47.82% | 54.400 | 0.1309 | 0.4514 |
| C2 cùng S1T1 | 43.53% | 32.24% | 45.90% | 57.600 | 0.1265 | 0.4290 |
| **C3 S1T1 — mới nhất** | **45.02%** | **34.92%** | **47.72%** | **55.375** | **0.1335** | **0.4554** |

- **B0:** detector YOLO26s từ vòng recall recovery, seed 42; mốc đối chiếu tám lớp.
- **C0/A1:** các detector tám lớp ở vòng V3; C0 warmup mụn trên ACNE-DET, A1 warmup trên ACNE04. Hai dòng dùng kết quả search ít vi phạm nhất để mô tả; chưa tìm được điểm feasible trong ngân sách khóa và chưa được chấp nhận làm candidate. Các tên này chỉ mang nghĩa trong vòng detector tám lớp.
- **C1:** NB1 kết hợp B0. **FT2:** YOLO26s học toàn ảnh và context có cửa sổ dịch. **C2 historical:** FT2 phụ trách sáu lớp, B0 phụ trách nodule và sẹo phì đại.
- **NB2 đơn:** RF-DETR Small cho cả tám lớp. **NB2 + B0 hai lớp:** RF-DETR phụ trách sáu lớp, B0 phụ trách nodule và sẹo phì đại.
- **C3 trước S1T1:** RF-DETR phụ trách bảy lớp, B0 chỉ nodule, dùng selector/ngưỡng cũ. **C2 cùng S1T1** là đối chứng có cùng phương pháp selector và ngưỡng với C3 mới nhất.

Số liệu đầy đủ, số đếm, nguồn báo cáo và hash trong khóa **`latest_completed_ai`** của [metrics.json](reports/publication/metrics.json). Các bảng cũ trong file được giữ làm lịch sử, không dùng thay kết quả mới nhất.

## Dữ liệu và cách đánh giá

| Thành phần | Quy mô / quy tắc |
|---|---|
| Nguồn chính | ACNE-DET, tám lớp có box tổn thương |
| Train | **190 ảnh, 20.814 annotation** |
| Validation chính | **40 ảnh, 4.491 annotation** |
| Chọn ngưỡng | **8 fold: fit 35 ảnh, chấm 5 ảnh held, ghép 40 ảnh** |
| Matching cho TP/FP/FN | IoU **0,5**, đúng lớp |
| AP50–95 | IoU 0,50:0,05:0,95, output tối đa 500 box; tính **trước ngưỡng vận hành** |
| Tiny recall | GT có căn diện tích box nhỏ hơn 8 pixel khi quy về cạnh dài 1280 |
| VAL38 phụ | Bỏ hai ảnh đã chỉ định khỏi held, giữ ngưỡng, không refit |
| Test lịch sử 45 ảnh | Không chạy trong vòng C3 S1T1 này |

Validation đã được dùng qua nhiều vòng phát triển. Các nhóm ảnh là nhóm suy diễn, chưa có ID bệnh nhân được xác minh. VAL38 không phải test độc lập; chưa có xác nhận mới trên cohort selfie điện thoại có nhãn chuyên gia. Điểm model chưa được hiệu chỉnh thành xác suất đúng và recall/precision trên VAL40 không phải accuracy của mọi ảnh người dùng.

## Huấn luyện RF-DETR NB2

| Thành phần | Cấu hình đã thực hiện |
|---|---|
| Khởi tạo | COCO RF-DETR Small gốc, head phân loại mới cho nhãn chuẩn |
| Seed được báo cáo | **2026** |
| Input train | Toàn ảnh + pool context cố định **1.585 view**, gồm 464 cửa sổ shift |
| Lịch | **60 epoch, 45.600 lượt input, 5.700 optimizer calls** |
| Batch | Microbatch 2 × accumulation 4, effective batch 8 |
| Độ phân giải | **1280** |
| Optimizer / loss | AdamW và loss RF-DETR native, AMP float16, EMA theo recipe đã khóa |
| Checkpoint chấm | **EMA cuối epoch 60**, không chọn best hoặc early stopping theo validation |
| Suy luận RF-DETR | 300 queries, native top 500 query/class pairs, FP32 không TF32 |
| Môi trường đã dùng | Python 3.12, PyTorch 2.11.0+cu128, torchvision 0.26.0+cu128, rfdetr 1.12.0; RTX 5050 Laptop 8 GB |

45.600 lượt input là các lượt lấy mẫu/augmentation từ 190 ảnh train, không phải 45.600 ảnh độc lập. Kết quả mới nhất được báo cáo ở đây là một seed đã đánh giá đầy đủ; chưa công bố độ ổn định ba seed của NB2.

## Phạm vi repository

README tập trung vào luồng nhận diện tám lớp và kết quả mới nhất đã hoàn tất. [Số liệu công khai](reports/publication/metrics.json) chỉ chứa thống kê tổng hợp; không có ảnh khuôn mặt, nhãn/dự đoán theo ảnh, tọa độ tổn thương, checkpoint hoặc đường dẫn máy cá nhân.

Mã và artifact đầy đủ của vòng nghiên cứu NB2/C3 đang được quản lý trong workspace thực nghiệm; bản công khai hiện chưa đóng gói toàn bộ pipeline mới để tái lập bằng một lệnh. Việc cập nhật tài liệu này không chuyển model phục vụ hoặc phát hành bundle C3. Các báo cáo/mã của những vòng trước được giữ làm lịch sử trong repository.

BinSpa AI là nguyên mẫu nghiên cứu hỗ trợ nhận diện hình ảnh. Cần đánh giá độc lập trước khi tuyên bố chất lượng trên selfie thực tế hoặc sử dụng kết quả cho quyết định chuyên môn.
