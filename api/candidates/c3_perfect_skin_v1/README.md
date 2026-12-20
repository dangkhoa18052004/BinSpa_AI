# C3 + Perfect Corp · Demo localhost nghiên cứu

Gateway riêng: **http://127.0.0.1:8013**. Gọi C3 trên 8012 qua HTTP; không nạp model thứ hai. Mặc định chỉ chạy local, seed 2026; có thể chọn 43/44. RF-DETR phụ trách bảy lớp, B0 phụ trách nodule; giữ S1/T1 và bundle hiện có. Perfect chỉ yêu cầu SD `pore`, `oiliness`.

Trạng thái bàn giao hiện tại: **OFFLINE_READY_LIVE_PENDING**. Xem `reports/c3_perfect_skin_v1/FINAL_REPORT.md` (báo cáo lưu cục bộ), `reports/c3_perfect_skin_v1/QA_REPORT.md` (báo cáo lưu cục bộ) và `reports/c3_perfect_skin_v1/NEXT_ACTION.md` (báo cáo lưu cục bộ). Không coi mock là bằng chứng API tài khoản hoạt động.

## Khởi chạy PowerShell

Từ thư mục gốc của repository, mở terminal thứ nhất nếu 8012 chưa chạy:

```powershell
& '.\.cache\skin_multicondition_v1\envs\rfdetr\Scripts\python.exe' -u api/candidates/c3_s1t1_local_demo_v1/server.py --port 8012
```

Terminal thứ hai nếu 8013 chưa chạy:

```powershell
.\api\candidates\c3_perfect_skin_v1\run_gateway.cmd
```

Mở `http://127.0.0.1:8013`. Không cần activate venv. Không chạy trùng hai server cùng cổng. Server C3 kiểm GPU; nếu game/job khác đang giữ GPU thì hoàn tất hoặc đóng ứng dụng đó rồi thử lại. Gateway vẫn mở và hiển thị lỗi từng nhánh.

Kiểm tra và dừng riêng gateway:

```powershell
Invoke-RestMethod http://127.0.0.1:8013/health
& '.\.cache\skin_multicondition_v1\envs\rfdetr\Scripts\python.exe' api/candidates/c3_perfect_skin_v1/control.py
```

Hoặc Ctrl+C trong đúng terminal đang chạy. Dừng C3 riêng bằng Ctrl+C ở terminal 8012, hoặc helper sẵn có:

```powershell
& '.\.cache\skin_multicondition_v1\envs\rfdetr\Scripts\python.exe' -m scripts.c3_s1t1_local_demo_v1.stop_server --port 8012
```

## Cấu hình Perfect khi đã xác minh tài khoản

Tạo key mới thay credential từng lộ. Không dán key vào chat, frontend hay lệnh có thể được ghi lịch sử. Tự nhập vào file local sau khi copy mẫu:

```powershell
Copy-Item api/candidates/c3_perfect_skin_v1/.env.example .env.c3_perfect_skin_v1
git check-ignore .env.c3_perfect_skin_v1
```

File này đã được Git ignore. Gateway chỉ đọc khi truyền `--env-file`; `run_gateway.cmd` tự dùng đúng file này nếu có. Không tự dò các file .env khác. Biến môi trường đã đặt sẽ được ưu tiên; thiếu key vẫn dùng được C3.

Chỉ bật `PERFECT_ACCOUNT_VERIFIED`/`PERFECT_ENABLED` trong phiên smoke đã được cho phép sau khi xác minh đúng Bearer API key, endpoint và SKU/giá. Flag là gate local; không tự chứng minh số dư, quyền thương mại hoặc billing thực. Luồng secret-exchange chưa hỗ trợ; không nhập Secret key, không thử nhiều host để đoán. Adapter hiện dùng Standard task **`/s2s/v2.1/task/skin-analysis`** từ OpenAPI chính thức, metadata file vẫn **`/s2s/v2.0/file`**. `format=json`, `dst_actions=["pore","oiliness"]`, không addons.

Kiểm tra xác thực/giá chỉ đọc, không gửi ảnh, không tạo task và không tự bật cloud:

```powershell
& '.\.cache\skin_multicondition_v1\envs\rfdetr\Scripts\python.exe' api/candidates/c3_perfect_skin_v1/preflight_perfect.py
```

Helper chỉ GET `/s2s/v2.0/credit/feature-cost` bằng API key trên host đã xác minh. Chỉ nhận SKU đúng endpoint v2.1, SD1–4 và một result_image; thiếu/khác version ghi UNKNOWN. Catalog không chứng minh quyền thực thi hay số dư. Endpoint số dư v1 yêu cầu access_token, nên helper không thử API key vào đó. Không in key, token hay raw response. Kiểm số dư và quyền trong dashboard; chỉ thông báo giá/quyền/balance không bí mật.

Lần smoke11:05 ngày23/11 đã tạo1 task, Perfect trảerror; C3 vẫn5 box/parity0diff. Bảng dashboard người dùng cung cấp xác nhận trừ9 rồi hoàn9, net0 units và balance sau hoàn40. Sổ giải tỏa reservation9 theo bằng chứng, giữ attempts1/guard/lịch sử; cloud hiện tắt, không tự thử lại. Diagnostics mới đã nạp sau restart, giữ mãengine whitelist/taskID riêng trongRAM và GET-only provider-status. Nó không phục hồi ID/mã lỗi đã mất của task11:05. Chi tiết tại LIVE_SMOKE/NEXT_ACTION; không reset sổ để vượt ngân sách.

Cập nhật lần2 qua UI11:36: GET task cũ xác nhận **error_src_face_out_of_bound** — mặt quá lớn hoặc bị cắt ngoài khung; dùng ảnh thấy trọn mặt, chụp xa hơn/có khoảng trống quanh mặt. Client đã sửa giữ mã runtime an toàn và UI giải thích rõ;51 test đạt. C3 vẫn5 box, Perfect chưa có metric/mask. Tổng2 task/debit18/refund18/net0, balance sau hoàn40, cloudoff và taskcap còn1. Không tạo task thứ ba nếu chưa có yêu cầu mới. Bằng chứng tại provider_error_attempt02/live_smoke_attempt02/billing_summary; không tự sửa hoặc gửi ảnh khác.

Chọn ảnh được phép gửi cloud trong UI, bật Perfect và tích ô đồng ý từng ảnh. Không dùng mẫu dataset QA để thử cloud. Mọi kết quả ghi bản nghiên cứu. Hai nguồn độc lập; không cộng box/score, không tạo điểm da chung. UI hiển thị raw_score; missing là null, mask riêng khi hệ tọa độ chưa xác minh.

Ngân sách smoke: tối đa **3 POST task / 10 units** tổng cộng. Dự toán công khai SD 9 units/task cần dashboard xác nhận; mức này chỉ cho phép một task trong trần 10. Sổ `runs/c3_perfect_skin_v1/smoke_budget.json` chỉ lưu số lần/units đã dự trù; giữ cả khi restart hoặc POST timeout. Không xóa sổ để thử lại. Units thực tế luôn ghi chưa xác minh đến khi đối chiếu dashboard. Không có tự nạp tiền.

## API và tính riêng tư

- `POST /api/skin/jobs`: multipart `image`, `seed`, `mode=local|hybrid`, `provider_consent=true|false`, `request_id` ngẫu nhiên 8–128 ký tự. Cần header `Origin: http://127.0.0.1:8013`. Trả 202 và ID; gửi lại cùng request ID + cùng nội dung trả lại job cũ trong phiên RAM. Đổi nội dung cùng ID trả 409.
- `GET /api/skin/jobs/<id>`: hai nhánh độc lập; queued/running/success/partial/error. Refresh chỉ GET, không tạo task. Restart không tự gửi lại ảnh.
- `/?job=<32-hex-ID>`: mở kết quả job còn trong RAM bằng GET; không gửi lại ảnh/task. Dùng link này để xem lần smoke do backend tạo, trước khi TTL hết hạn.
- `GET /health`: ba boolean gateway/C3 reachable/provider configured. Reachable không có nghĩa GPU đang rảnh.

C3 nhận nguyên bytes, không đổi threshold. Perfect nhận JPEG bỏ EXIF/metadata sau chuẩn hóa hướng, giảm kích thước tối đa 2560 px, không upscale cạnh nhỏ hơn 480 px. Không gate C3 theo mặt/mờ.

Một job đang chạy, hai job chờ; tối đa 32 kết quả lưu RAM. Ảnh upload, multipart và kết quả ở RAM, TTL 15 phút sau terminal; dừng process giải phóng RAM. Không ghi ảnh/mask/URL ký vào report. Dịch vụ C3 hiện có quản lý dữ liệu theo contract riêng; Perfect có chính sách giữ dữ liệu phía cloud riêng. Không hứa xóa dữ liệu cloud theo TTL local.

Provider: HTTPS host cố định, không redirect, storage allowlist exact; không chuyển Bearer sang storage. GET retry/backoff/Retry-After, connect 10s/read 30s/deadline 120s/30 polls. POST tạo task không retry. Hết chờ local không xác nhận đã hủy cloud hay miễn phí. ZIP/HTML/schema chưa biết bị từ chối, không giải nén hay đoán. Không có public bind/tunnel/CORS tùy ý.

## Kiểm thử

```powershell
& '.\.cache\skin_multicondition_v1\envs\rfdetr\Scripts\python.exe' tests/c3_perfect_skin_v1/run_qa.py
# Sau khi 8012/8013 chạy và GPU rảnh; cloud phải tắt:
& '.\.cache\skin_multicondition_v1\envs\rfdetr\Scripts\python.exe' tests/c3_perfect_skin_v1/local_parity.py
```

Offline tests tiêm transport giả và chặn network, không dùng credits. NodeVM kiểm app.js/DOM contract; không thay thế QA trực quan trên trình duyệt. Parity dùng ba mẫu cố định local, một mẫu mỗi seed; không gửi Perfect, không train, không chạy lại 45 ảnh test lịch sử. Latency parity chỉ là số đo smoke, không p95.
