# C3 S1T1 · Demo localhost nghiên cứu

**Bản nghiên cứu riêng**, hỗ trợ ba seed 2026/43/44. RF-DETR NB2 phụ trách bảy lớp, B0 phụ trách nodule; giữ S1 và phương pháp chọn ngưỡng T1 đã đánh giá.

## Mở demo

Server của phiên bàn giao ở **http://127.0.0.1:8012**. Chỉ truy cập trên máy này; địa chỉ 127.0.0.1 trên điện thoại sẽ trỏ về chính điện thoại.

Để tự chạy trong PowerShell tại gốc workspace:

```powershell
& '.cache/skin_multicondition_v1/envs/rfdetr/Scripts/python.exe' -u api/candidates/c3_s1t1_local_demo_v1/server.py --port 8012
```

Không cần activate venv hoặc đổi ExecutionPolicy. Có thể mở `api/candidates/c3_s1t1_local_demo_v1/run_demo.cmd`. Nếu demo đã chạy, dùng phiên hiện có, không mở server thứ hai trên cùng port/GPU.

Chọn một seed, upload JPG/PNG/WebP dưới 15 MiB và tối đa 40 MP, rồi nhấn **Phân tích ảnh**. Bật/tắt box hoặc chọn dòng dự đoán để làm nổi vùng. Giao diện hiển thị tám loại, score, nguồn RF-DETR/B0, seed đang dùng, thời gian và thông tin ngưỡng. Đổi seed sẽ xóa kết quả trước; nhấn phân tích để chạy lại.

Ảnh không bị từ chối chỉ vì thiếu sáng, mờ hoặc không đủ mặt. Tệp hỏng, định dạng chưa hỗ trợ, quá dung lượng/kích thước hoặc GPU không sẵn sàng được báo lỗi kỹ thuật. HEIC/HEIF chưa hỗ trợ; dùng JPG.

Dừng server do bạn khởi chạy bằng **Ctrl+C**. Để dừng đúng server C3 đang chạy ẩn trong phiên bàn giao:

```powershell
& '.cache/skin_multicondition_v1/envs/rfdetr/Scripts/python.exe' -m scripts.c3_s1t1_local_demo_v1.stop_server --port 8012
```

Lệnh dừng xác minh đúng command line/workspace trước khi chấm dứt riêng process demo. Nếu còn lock của process đã thoát, lần chạy mới nhận biết PID/create_time và lưu lock cũ trước khi nhận GPU.

## Ngưỡng dành cho ảnh mới

`configs/c3_s1t1_local_demo_v1/bundle.json` chứa bộ ngưỡng **riêng từng seed**, hash bốn checkpoint và code nguồn. T1 được fit trên **toàn bộ 40 ảnh validation**; không chọn một fold, trung bình các fold hoặc dùng ngưỡng held-fold tùy tiện. Nodule cố định theo ngưỡng full-fit C2 historical **0.22265625**; bảy lớp khác được fit theo đúng T1 đã đánh giá.

Đã tái lập T0 grid/khởi tạo và kết quả T1 cho cả ba seed: thresholds, grid hash, số phép đánh giá và feasibility đều khớp báo cáo gốc. Không thêm search, margin, seed hoặc checkpoint. Bundle là gói hiệu chỉnh **phát triển** để áp dụng thống nhất cho ảnh mới, chưa phải bằng chứng tổng quát hóa. Không fit ngưỡng khi upload, không có thanh trượt confidence để đổi policy, và không lấy metric held để tuyên bố độ đúng của demo full-fit.

Trên chính VAL40 dùng để fit, nodule ở bộ full-fit này có 18 TP / 18 FP cho cả ba seed; kết quả held của nghiên cứu là 17 TP / 18 FP. Khác biệt do bộ ngưỡng và phạm vi đánh giá, không phải một cải thiện mới được xác nhận. Không so trực tiếp số full-fit với held để quảng bá demo.

|Seed|closed|open|papule|pustule|nodule|melasma|atrophic|hypertrophic|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|2026|0.493436843|0.589219607|0.602333914|0.658213092|0.222656250|0.500293050|0.615396105|0.475660371|
|43|0.529156582|0.576212659|0.584066153|0.671005618|0.222656250|0.482925892|0.609572530|0.541441511|
|44|0.565251976|0.555300176|0.560056150|0.495576531|0.222656250|0.510663606|0.574614093|0.401079574|

## Đối chiếu và tốc độ

- Full selector trước threshold: **120/120** trường hợp khớp chính xác output nghiên cứu, gồm identity/order/score/box.
- Upload HTTP online: **120/120** trường hợp khớp output nghiên cứu khi áp cùng full-T1; B0 thực sự chạy online trên từng ảnh, không lấy raw cache để phục vụ.
- Contract: box atol 1e-4 pixel, score atol 1e-6; class/source/tile/order exact. Max box abs=0; max score abs=0. Decode PIL+EXIF khớp pixel OpenCV trên 40 ảnh.
- 9 test HTTP đạt: ba seed, EXIF/preview, JPEG/PNG/WebP, ảnh lỗi/định dạng giả, giới hạn file/pixel, static assets, nhãn nghiên cứu và tách API cũ. Test Node DOM trên app.js thật đạt cho upload/đổi seed/xóa kết quả cũ/box/list/model/timing. **Chưa kiểm tra trực quan trong trình duyệt thực:** công cụ native/browser không kết nối được; Node DOM không thay thế visual QA.

Đo trên RTX 5050 Laptop 8 GiB, hai warmup rồi 40 ảnh cho mỗi seed, một HTTP request và một job GPU của demo tại một thời điểm:

|Seed|Suy luận p50 / p95|HTTP p50 / p95|Nạp / đổi model|VRAM reserved đỉnh|
|---|---:|---:|---:|---:|
|2026|4.466s / 6.276s|5.893s / 7.891s|3.907s|0.523GiB|
|43|4.455s / 5.697s|5.957s / 7.328s|2.211s|0.523GiB|
|44|4.388s / 5.703s|5.825s / 7.318s|1.956s|0.523GiB|

Suy luận gồm cả RF-DETR + B0 online và NMS/S1/T1; HTTP gồm upload, decode, preview và truyền kết quả localhost. Lần nạp hoặc đổi seed có thời gian riêng; lần đầu còn có B0 setup. HTTP dùng một worker GPU cố định, các upload đồng thời được xếp hàng. OBS/Windows DWM vẫn mở; bảng này không phải benchmark máy trống. Phép đo cuối không chạy song song kiểm tra CPU selector; các lần thử trước vẫn giữ log. Kết quả phụ thuộc kích thước ảnh, phần cứng và tải nền; chưa cam kết SLA realtime.

## Cấu trúc và phạm vi

- Giao diện/API riêng: `api/candidates/c3_s1t1_local_demo_v1/`.
- Runtime/đóng gói/QA: `scripts/c3_s1t1_local_demo_v1/`.
- Bundle: `configs/c3_s1t1_local_demo_v1/bundle.json`.
- Bằng chứng: `reports/c3_s1t1_local_demo_v1/`.
- `GET /api/models`: ba seed và cấu hình ngưỡng; `POST /api/analyze`: multipart `image`, `seed`; `GET /health`: trạng thái seed đã nạp.

Gói ZIP bàn giao chứa code/UI/bundle/ngưỡng/báo cáo, **không sao ảnh/checkpoint**. Nó chạy trong workspace BinSpa hiện có với môi trường RF-DETR đã cài và source helper/checkpoint đã xác minh. Không cần nâng package hoặc Internet sau khi có đủ artifact; chưa phải bộ cài độc lập cho máy mới. Preview đã chuẩn hóa EXIF và kết quả chỉ được xử lý trong RAM; server không lưu ảnh upload xuống đĩa.

Mọi kết quả hiển thị **BẢN NGHIÊN CỨU**, kết luận **SEED_SENSITIVE**. Score không phải xác suất đúng; không phát hiện không đồng nghĩa da sạch. Không chọn winner; mặc định seed2026 theo thứ tự canonical. Demo mới không thay API/serving cũ và không deploy.
