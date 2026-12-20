# skin_multicondition_v1 — đợt A

Đọc `reports/skin_multicondition_v1/STAGE_A_REPORT.md`, `task_board.csv` và `SELF_REVIEW.md`
để tiếp tục. Hướng dẫn gốc: `docs/AGENT_EXECUTION_PLAN_SKIN_MULTICONDITION_V1.md`.
Đợt này chỉ P00–P07; không đổi serving hoặc khởi động benchmark dài.

Từ root repo, dùng `venv/Scripts/python.exe`; mọi lệnh dưới là module Python:

```powershell
# Chỉ cài evaluator vào thư mục riêng, không thay package demo.
venv/Scripts/python.exe -m pip install --target .cache/skin_multicondition_v1/python --no-deps pycocotools==2.0.11

# Kiểm tra trạng thái hiện có (không build lại dataset đã khóa).
venv/Scripts/python.exe -m unittest discover -s tests/skin_multicondition_v1 -v
Get-Content reports/skin_multicondition_v1/task_board.csv
Get-Content reports/skin_multicondition_v1/pilot/yolo26s.json

# Chỉ dùng khi tái lập trong workspace chưa có artifact: các lệnh từ chối ghi đè.
venv/Scripts/python.exe -m scripts.skin_multicondition_v1.preflight
venv/Scripts/python.exe -m scripts.skin_multicondition_v1.data.build
venv/Scripts/python.exe -m scripts.skin_multicondition_v1.data.qa
# Phải xem ảnh QA và ghi quyết định đúng kết quả quan sát trước khi khóa G1.
# record_preparation.py lưu kết quả đã được xem trong phiên ngày 10/11/2026,
# không dùng để tự khẳng định visual review trên một dataset khác.
```

Pilot đã chạy với ID `skin_multicondition_v1_yolo26s_A_s42_pilot_20261110_01`.
Checkpoint ở `runs/skin_multicondition_v1/<run_id>/weights/`:
`best.pt` cho inference, `resume.pt` giữ live model/EMA, optimizer, scheduler, scaler và RNG.
Hai epoch đã hoàn tất; không resume run này để tự mở rộng thành train dài.

```powershell
# Cho pilot mới được giao, dùng run_id mới. CLI giới hạn 2 epoch.
venv/Scripts/python.exe -m scripts.skin_multicondition_v1.pilot --phase first --run-id skin_multicondition_v1_yolo26s_A_s42_pilot_NEWID
# Sau status PAUSED_FOR_RESUME_CHECK, process mới chạy tiếp epoch2.
venv/Scripts/python.exe -m scripts.skin_multicondition_v1.pilot --phase resume --run-id skin_multicondition_v1_yolo26s_A_s42_pilot_NEWID
```

GPU lock dùng PID và create_time, từ chối process compute khác; khóa cũ chỉ được archive khi xác minh owner đã hết.
Không xóa khóa của process đang sống. Sau lỗi, đọc run_manifest.exceptions và log trước khi retry.
Chỉ resume khi snapshot còn epoch để chạy; lỗi xảy ra sau khi train đã xong cần làm lại bước export/replay,
không kéo dài lịch train. Resume không cam kết bitwise equivalence vì framework không giữ gradient dư và iterator.

Metric checkpoint là common AP500 ở **native validation padding**. `val_metrics.json` của predictor
dùng padding tối thiểu, phải báo riêng. `validation_replay_rect/metrics.json` chấm lại checkpoint ở đúng
profile validation; score thấp của pilot không phải đánh giá sản phẩm. Ngưỡng .25 chỉ minh họa P/R/F1,
không phải policy được chọn. Không chạy inference trên test khi chưa khóa bundle theo P20.

Dữ liệu, ảnh QA, log/checkpoint và báo cáo chi tiết nằm trong các thư mục đã gitignore;
không commit khuôn mặt hoặc upload dữ liệu. Giữ root README và active API nguyên trạng.
