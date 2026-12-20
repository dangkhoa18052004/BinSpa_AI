# C3 + Skinive · Demo localhost nghiên cứu

Gateway riêng: **http://127.0.0.1:8014**. C3 được gọi qua HTTP ở cổng 8012, dùng nguyên `C3Client` của gateway 8013 và không nạp model thứ hai. Mặc định seed 2026, có thể chọn 43/44. RF-DETR phụ trách bảy lớp, B0 phụ trách nodule; S1/T1 và bundle giữ nguyên. Perfect (8013) vẫn tắt và không được gọi.

Trạng thái: **OFFLINE_READY_LIVE_PENDING** về chức năng và **TASK_SCOPE_MISMATCH** về phạm vi tám lớp. Skinive Face Scanner chỉ trả concern tổng quát cho toàn ảnh kèm confidence 0–1; không có box/mask và không có comedone/sẩn/mụn mủ/nốt/nám/sẹo. Chi tiết trong `reports/c3_skinive_demo_v1/CAPABILITY_MATRIX.md` (báo cáo lưu cục bộ), `reports/c3_skinive_demo_v1/FINAL_REPORT.md` (báo cáo lưu cục bộ), `reports/c3_skinive_demo_v1/NEXT_ACTION.md` (báo cáo lưu cục bộ) và `reports/c3_skinive_demo_v1/DEMO_RUNBOOK.md` (báo cáo lưu cục bộ).

## Khởi chạy (PowerShell, tại thư mục gốc của repository)

Terminal 1, chạy C3 nếu 8012 chưa chạy:

```powershell
& '.\.cache\skin_multicondition_v1\envs\rfdetr\Scripts\python.exe' -u api/candidates/c3_s1t1_local_demo_v1/server.py --port 8012
```

Terminal 2, chạy gateway:

```powershell
.\api\candidates\c3_skinive_demo_v1\run_gateway.cmd
```

Mở `http://127.0.0.1:8014`. Kiểm tra và dừng:

```powershell
Invoke-RestMethod http://127.0.0.1:8014/health
.\api\candidates\c3_skinive_demo_v1\stop_gateway.ps1
& '.\.cache\skin_multicondition_v1\envs\rfdetr\Scripts\python.exe' -m scripts.c3_s1t1_local_demo_v1.stop_server --port 8012
```

C3 cần GPU. Nếu game hoặc ứng dụng khác (ví dụ client Liên Minh) đang giữ GPU, C3 báo "GPU đang bận". Đóng ứng dụng đó rồi bấm Phân tích lại.

## Cấu hình Skinive (chỉ khi đã có đủ điều kiện)

```powershell
Copy-Item api/candidates/c3_skinive_demo_v1/.env.example .env.c3_skinive_demo_v1   # không ghi đè nếu đã có
git check-ignore .env.c3_skinive_demo_v1
```

- `SKINIVE_WIDGET_KEY`: key trong link widget (Dashboard → Products → nút globe). Chỉ key này tạo được scan, và mỗi scan tiêu một lượt.
- `SKINIVE_API_TOKEN` + `SKINIVE_PRODUCT_ID`: token quản trị, chỉ dùng để GET products/usage/history. Không tạo được scan.
- Host scanner: điền `direct_api.base_url` (chỉ origin `https://…`, không kèm key) vào `configs/c3_skinive_demo_v1/provider_contract.json` và đổi `status` thành `VERIFIED` **sau khi** đối chiếu với link widget của chính tài khoản. Không tự đoán host.
- `SKINIVE_ENABLED=true`, `SKINIVE_SCAN_CAP=1` cho scan đầu tiên. Sau khi xem kết quả, tối đa nâng lên 5 cho cả vòng.

Kiểm tra định dạng file env (không mạng, không in giá trị key/token):

```powershell
& '.\.cache\skin_multicondition_v1\envs\rfdetr\Scripts\python.exe' api/candidates/c3_skinive_demo_v1/check_local_env.py
```

Kiểm tra tài khoản chỉ bằng GET, không gửi ảnh, không dùng widget key:

```powershell
& '.\.cache\skin_multicondition_v1\envs\rfdetr\Scripts\python.exe' api/candidates/c3_skinive_demo_v1/preflight_skinive.py
```

## Thử nghiệm Dermatology API (một ảnh, CLI, ngoài gateway)

Chi tiết và lý do: `reports/c3_skinive_demo_v1/DERM_PROBE.md` (báo cáo lưu cục bộ). Cần `SKINIVE_DERM_API_TOKEN` trong `.env.c3_skinive_demo_v1`; `SKINIVE_ENABLED` giữ `false` (gateway không dùng token này).

```powershell
$py = '.\.cache\skin_multicondition_v1\envs\rfdetr\Scripts\python.exe'
# 1. Offline: tạo đúng file sẽ gửi (ảnh cận, hoặc khoanh vùng x0,y0,x1,y1 theo pixel ảnh đã xoay EXIF)
& $py api/candidates/c3_skinive_demo_v1/derm_probe.py prepare --image <ảnh> [--crop x0,y0,x1,y1]
# Mở runs\c3_skinive_demo_v1\derm_probe_payload.jpg: một tổn thương, KHÔNG có khuôn mặt.
# 2. Chỉ khi đồng ý gửi Skinive: đọc CHECKS "made" trên Dashboard (N), rồi
& $py api/candidates/c3_skinive_demo_v1/derm_probe.py send --image <ảnh> [--crop ...] --consent-send-to-skinive --dashboard-made-before N --expect-sha <SHA từ bước 1>
# 3. Đọc lại CHECKS trên Dashboard (M)
& $py api/candidates/c3_skinive_demo_v1/derm_probe.py reconcile --dashboard-made-after M
& $py api/candidates/c3_skinive_demo_v1/derm_probe.py status
```

## API

- `POST /api/skin/jobs`: multipart `image`, `seed`, `mode=local|hybrid`, `provider_consent`, `request_id`. Cần header `Origin: http://127.0.0.1:8014`. Gửi lại cùng request ID và cùng nội dung thì nhận lại job cũ.
- `GET /api/skin/jobs/<id>`: hai nhánh độc lập C3/Skinive; trạng thái success/partial/error/skipped. Refresh chỉ đọc lại, không tạo scan.
- `GET /api/skinive/receipts`: sổ lượt local (không có scan ID, chỉ fingerprint).
- `GET /api/skinive/receipts/<receipt>/scan`: đọc lại scan đã có ID qua history (GET). Kết quả không gắn với ảnh đang chọn.
- `GET /health`: trạng thái gateway, C3, contract và lý do Skinive chưa sẵn sàng.

## An toàn lượt scan

- Sổ `runs/c3_skinive_demo_v1/scan_ledger.json` (gitignored) đặt chỗ **trước** khi gửi và ghi scan ID **ngay khi nhận**. Sổ giữ qua restart, ghi nguyên tử, không lưu key/ảnh/raw response.
- POST scan chỉ gửi một lần. Timeout, 5xx hoặc response không đọc được thì biên nhận chuyển "uncertain" và chặn scan tiếp theo cho tới khi đối chiếu Usage:

```powershell
& '.\.cache\skin_multicondition_v1\envs\rfdetr\Scripts\python.exe' api/candidates/c3_skinive_demo_v1/reconcile_receipt.py --list
```

- 401/402/503 theo tài liệu được ghi là lỗi xác định. Lượt vẫn được tính bảo thủ cho tới khi đối chiếu.

## Kiểm thử

```powershell
& '.\.cache\skin_multicondition_v1\envs\rfdetr\Scripts\python.exe' tests/c3_skinive_demo_v1/run_qa.py
# Khi 8012 + 8014 chạy, GPU rảnh, Skinive tắt:
& '.\.cache\skin_multicondition_v1\envs\rfdetr\Scripts\python.exe' tests/c3_skinive_demo_v1/local_parity.py --samples 1
```
