"""Seal local demo bundle, parity/latency reports and reproducible run commands."""
import shutil
import zipfile
from .common import *

def main():
    assert not (RF/'FINAL_REPORT.md').exists()
    parity=read_json(RF/'online_parity.json');assert parity['status']=='PASS' and parity['comparisons']==120
    selector=read_json(RF/'selector_parity.json');assert selector['status']=='PASS_EXACT_ALL_PROPOSALS'
    assert read_json(RF/'threshold_checks.json')['status']=='PASS'
    assert read_json(RF/'http_tests.json')['status']==read_json(RF/'frontend_tests.json')['status']=='PASS'
    http_count=read_json(RF/'http_tests.json')['tests']
    latency=read_json(RF/'latency.json');bundle=read_json(CF/'bundle.json');preserved=protect()
    table=['|Seed|Suy luận p50 / p95|HTTP p50 / p95|Nạp / đổi model|VRAM reserved đỉnh|','|---|---:|---:|---:|---:|']
    cold={r['seed']:r for r in latency['cold_load']}
    for s in SEEDS:
        r=latency['seeds'][str(s)]
        table.append(f"|{s}|{r['inference_p50_ms']/1000:.3f}s / {r['inference_p95_ms']/1000:.3f}s|{r['HTTP_p50_ms']/1000:.3f}s / {r['HTTP_p95_ms']/1000:.3f}s|{cold[s]['model_load_ms']/1000:.3f}s|{r['peak_reserved_GiB']:.3f}GiB|")
    threshold_table=['|Seed|closed|open|papule|pustule|nodule|melasma|atrophic|hypertrophic|','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for s in SEEDS:threshold_table.append('|'+str(s)+'|'+'|'.join(f'{v:.9f}' for v in bundle['models'][str(s)]['thresholds'])+'|')
    readme=f'''# C3 S1T1 · Demo localhost nghiên cứu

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

{chr(10).join(threshold_table)}

## Đối chiếu và tốc độ

- Full selector trước threshold: **120/120** trường hợp khớp chính xác output nghiên cứu, gồm identity/order/score/box.
- Upload HTTP online: **120/120** trường hợp khớp output nghiên cứu khi áp cùng full-T1; B0 thực sự chạy online trên từng ảnh, không lấy raw cache để phục vụ.
- Contract: box atol 1e-4 pixel, score atol 1e-6; class/source/tile/order exact. Max box abs={parity['max_box_abs']:.12g}; max score abs={parity['max_score_abs']:.12g}. Decode PIL+EXIF khớp pixel OpenCV trên 40 ảnh.
- {http_count} test HTTP đạt: ba seed, EXIF/preview, JPEG/PNG/WebP, ảnh lỗi/định dạng giả, giới hạn file/pixel, static assets, nhãn nghiên cứu và tách API cũ. Test Node DOM trên app.js thật đạt cho upload/đổi seed/xóa kết quả cũ/box/list/model/timing. **Chưa kiểm tra trực quan trong trình duyệt thực:** công cụ native/browser không kết nối được; Node DOM không thay thế visual QA.

Đo trên RTX 5050 Laptop 8 GiB, hai warmup rồi 40 ảnh cho mỗi seed, một HTTP request và một job GPU của demo tại một thời điểm:

{chr(10).join(table)}

Suy luận gồm cả RF-DETR + B0 online và NMS/S1/T1; HTTP gồm upload, decode, preview và truyền kết quả localhost. Lần nạp hoặc đổi seed có thời gian riêng; lần đầu còn có B0 setup. HTTP dùng một worker GPU cố định, các upload đồng thời được xếp hàng. OBS/Windows DWM vẫn mở; bảng này không phải benchmark máy trống. Phép đo cuối không chạy song song kiểm tra CPU selector; các lần thử trước vẫn giữ log. Kết quả phụ thuộc kích thước ảnh, phần cứng và tải nền; chưa cam kết SLA realtime.

## Cấu trúc và phạm vi

- Giao diện/API riêng: `api/candidates/c3_s1t1_local_demo_v1/`.
- Runtime/đóng gói/QA: `scripts/c3_s1t1_local_demo_v1/`.
- Bundle: `configs/c3_s1t1_local_demo_v1/bundle.json`.
- Bằng chứng: `reports/c3_s1t1_local_demo_v1/`.
- `GET /api/models`: ba seed và cấu hình ngưỡng; `POST /api/analyze`: multipart `image`, `seed`; `GET /health`: trạng thái seed đã nạp.

Gói ZIP bàn giao chứa code/UI/bundle/ngưỡng/báo cáo, **không sao ảnh/checkpoint**. Nó chạy trong workspace BinSpa hiện có với môi trường RF-DETR đã cài và source helper/checkpoint đã xác minh. Không cần nâng package hoặc Internet sau khi có đủ artifact; chưa phải bộ cài độc lập cho máy mới. Preview đã chuẩn hóa EXIF và kết quả chỉ được xử lý trong RAM; server không lưu ảnh upload xuống đĩa.

Mọi kết quả hiển thị **BẢN NGHIÊN CỨU**, kết luận **SEED_SENSITIVE**. Score không phải xác suất đúng; không phát hiện không đồng nghĩa da sạch. Không chọn winner; mặc định seed2026 theo thứ tự canonical. Demo mới không thay API/serving cũ và không deploy.
'''
    (APP/'README.md').write_text(readme,encoding='utf8')
    (RF/'RUNBOOK.md').write_text(readme,encoding='utf8')
    report=dict(at=now(),status='COMPLETE',url='http://127.0.0.1:8012',research_only=True,seeds=SEEDS,
        threshold_profile='FULL_VAL40_T1_NEW_IMAGE_RESEARCH',held_fold_thresholds_used=False,training_added=False,
        threshold_reproduction=read_json(RF/'threshold_checks.json')['status'],selector_parity=selector['status'],HTTP_online_parity=parity['status'],
        latency=latency['seeds'],HTTP_tests=read_json(RF/'http_tests.json')['status'],frontend_DOM_tests=read_json(RF/'frontend_tests.json')['status'],
        visual_browser_QA='NOT_PERFORMED: native/browser control pipe unavailable',prior_serving_unchanged=preserved,
        bundle_sha256=sha(CF/'bundle.json'),new_predictions_claim='research only; fullcalibration not held/generalization',
        source_dependency_hashes=bundle['frozen_source_hashes'])
    write_json(RF/'completion.json',report)
    md=f'''# Demo localhost C3 S1T1 — hoàn tất

Demo riêng: **http://127.0.0.1:8012**. Hỗ trợ ba seed2026/43/44, RF-DETR NB2 cho bảy lớp và B0 chỉ nodule. Full NMS0.70 → S1 quota63/437, chuyển suất thừa, tổng tối đa500 → T1 riêng từng lớp. Không train hoặc thay serving/API cũ.

Ngưỡng được đóng gói từ **T1 fit toàn VAL40**, tái lập chính xác cả ba seed; không dùng held-fold. Đây là calibration phát triển, chưa có xác nhận độc lập. UI ghi BẢN NGHIÊN CỨU/SEED_SENSITIVE, cho chọn seed, upload và xem box/nhãn/score/thời gian/model.

Full-S1 prethreshold parity **120/120 exact**; HTTP online operating output **120/120 PASS**. Max box diff {parity['max_box_abs']:.12g}px, max score diff {parity['max_score_abs']:.12g}. Cả hai detector chạy online khi đo. {http_count} HTTP tests và Node DOM frontend tests đạt. Chưa có visual QA trên trình duyệt thực do helper không kết nối được.

{chr(10).join(table)}

Đo hai warmup + 40 request/seed sau khi cố định một worker GPU cho toàn bộ HTTP. OBS/DWM giữ nguyên; phép đo cuối không chạy song song kiểm tra CPU selector. Đây là latency máy hiện tại, chưa phải SLA. Xem `latency.json`, `parity_by_image.csv`, `selector_parity.json`, `threshold_checks.json`, `completion.json` và `RUNBOOK.md`.

Lệnh chạy tạiworkspace:

```powershell
& '.cache/skin_multicondition_v1/envs/rfdetr/Scripts/python.exe' -u api/candidates/c3_s1t1_local_demo_v1/server.py --port 8012
```

Server bind127.0.0.1; không deploy hoặc phát mạng. Đọc RUNBOOK để dừng đúng demo hoặc chạy port khác. Upload xử lý trong RAM, không lưu ảnh. Gói ZIP không chứa dataset/weights; dùng artifact có sẵn đã hash trong workspace.
'''
    (RF/'FINAL_REPORT.md').write_text(md,encoding='utf8')
    files={p.relative_to(ROOT).as_posix():dict(sha256=sha(p),bytes=p.stat().st_size) for d in [CF,RF,APP,CODE] for p in d.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.name!='evidence_inventory.json'}
    write_json(RF/'evidence_inventory.json',dict(at=now(),status='COMPLETE',files=files,excluded=['self','pycache','mutable runlogs'],protected=protect(),
        bundle_sha256=sha(CF/'bundle.json'),checkpoints_packaged=False,images_packaged=False))
    package=UF/'C3_S1T1_LOCAL_DEMO_WORKSPACE.zip';assert not package.exists()
    with zipfile.ZipFile(package,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in [*APP.rglob('*'),*CODE.rglob('*'),*CF.rglob('*')]:
            if p.is_file() and '__pycache__' not in p.parts:z.write(p,p.relative_to(ROOT).as_posix())
        for name in ['RUNBOOK.md','FINAL_REPORT.md','completion.json','threshold_checks.json','online_parity.json','selector_parity.json','latency.json',
            'parity_by_image.csv','latency_by_image.csv','http_tests.json','frontend_tests.json','static_checks.json','HTTP_worker_change.json','evidence_inventory.json']:
            p=RF/name;z.write(p,p.relative_to(ROOT).as_posix())
    with zipfile.ZipFile(package) as z:assert z.testzip() is None
    write_json(RF/'delivery.json',dict(at=now(),status='COMPLETE_VERIFIED',url='http://127.0.0.1:8012',
        package=package.relative_to(ROOT).as_posix(),package_sha256=sha(package),package_bytes=package.stat().st_size,protected=protect()))
    print('LOCAL_DEMO_COMPLETE',package,latency['seeds'],flush=True)

if __name__=='__main__':main()
