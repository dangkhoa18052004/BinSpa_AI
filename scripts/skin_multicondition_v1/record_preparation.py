"""Record the completed visual self-check and freeze stage-A protocol before GPU work."""
import json
from .common import ROOT, DATA, REPORT, CONFIG, LABELS, now, sha, read_json, write_json, write_csv, code_snapshot, command


def main():
    if (REPORT/'gates/G1.json').exists():raise SystemExit('G1 already frozen; use a new decision, not an overwrite.')
    audit=read_json(REPORT/'data_audit.json')
    build=read_json(DATA/'build.json')
    checks=command([str(ROOT/'venv/Scripts/python.exe'),'-m','unittest','discover','-s','tests/skin_multicondition_v1','-v'])
    write_json(REPORT/'tests_pre_pilot.json',checks)
    if checks['exit_code']!=0:raise RuntimeError('tests failed')
    observations=[
        {'source_id':26,'annotation_id':260007,'kind':'tiny_source_region','decision':'retain author label; no clinical relabeling'},
        {'source_id':111,'annotation_id':1110011,'kind':'tiny_source_region','decision':'retain author label; no clinical relabeling'},
        {'source_id':275,'annotation_id':2750041,'kind':'visual_label_ambiguity_pustule','decision':'retain source label; specialist review required before correction'},
        {'source_id':226,'annotation_id':2260072,'kind':'melasma_tiny_region_and_taxonomy_uncertainty','decision':'source semantics unverified; do not relabel as dark spot or claim clinical confirmation'},
    ]
    write_json(REPORT/'label_qa/specialist_review.json',observations)
    dedup=[]
    for pair in audit['near_duplicate_candidates']:
        dedup.append(dict(pair,review='viewed side-by-side; visible image content differs, not an identical/resized copy',
                          final_decision='retain inherited split; no identity inference; patient independence remains unverified'))
    write_json(REPORT/'label_qa/dedup_review.json',dedup)
    (REPORT/'label_qa.md').write_text('''# P04 — tự kiểm tra trực quan

Đã mở và xem đủ 8 contact sheet (5 vùng/lớp = 40 vùng), 5 cặp pHash và 3 sheet lỗi kỹ thuật.
Danh sách image_id/annotation_id nằm trong label_qa/index.json. Đây là tự kiểm tra của agent,
không phải review độc lập hay xác minh chuyên môn da liễu.

- Box đỏ bao polygon xanh trên mẫu; không thấy hoán đổi trục hoặc scale sai.
- 7 polygon chạm/vượt mép: clip trong bản dẫn xuất; giữ nguyên points và source bbox trong manifest.
  Hai annotation test ID 230 chỉ được xem để kiểm tra geometry tại mép, không có dự đoán test.
- 7 sai khác mirror >1 px trùng đúng các vùng vượt biên; nguồn chuẩn là polygon tác giả.
- 5 cặp pHash <=4 có khác biệt nội dung ảnh khi xem cạnh nhau; không có bằng chứng là bản sao
  resize/trùng ảnh. Giữ split cũ; không dùng hình ảnh để xác nhận danh tính/người khác nhau.
- Mẫu rất nhỏ/mờ và một số nhãn pustule/melasma cần chuyên gia làm rõ. Ghi trong
  label_qa/specialist_review.json; giữ nhãn nguồn. Không có bằng chứng kỹ thuật xác nhận thiếu target
  để cách ly cả ảnh. Việc giữ lại là giả định nhãn nguồn cho nghiên cứu, không phải xác nhận đúng nhãn.
- Nevus/other vẫn trong manifest, không gộp thành 8 lớp. Loss của detector xem vùng ngoài target
  như background thông thường; không tuyên bố có ignore-region hoặc negative được xác minh.

Kết luận: đạt kiểm tra kỹ thuật P04, kèm giới hạn annotation completeness và taxonomy nguồn.
''',encoding='utf-8')
    protocol='''# Giao thức skin_multicondition_v1 — đợt A

Khóa trước pilot, phiên bản skin_protocol_v1.0; cấu hình máy đọc tại configs/skin_multicondition_v1/benchmark.yaml.
Phạm vi đã giao: P00–P07, nghiên cứu/demo trên máy hiện tại, 2 epoch kỹ thuật; không full benchmark.
Scope/taxonomy/model roster đầy đủ ở scope.json và labels.yaml. Giao thức mới ưu tiên kế hoạch bàn giao
10/11/2026: không yêu cầu selfie gán nhãn, không dùng quality gate để chặn ảnh đọc được.

## Dữ liệu và giới hạn

ACNE-DET tác giả: 276 ảnh/31.777 shape. Baseline 275 ảnh/29.624 target box; 190 train,40 val,45 test.
ID 40 ngoài split. Polygon tác giả min/max rồi clip biên, giữ geometry gốc và lý do trong manifest.
Mirror chỉ đối chiếu, không cohort thứ hai. Hai export cùng manifest; COCO/Torchvision ID=canonical+1,
YOLO ID=canonical; background Torchvision=0. Không gộp nevus/other/cyst/dark spot/keloid.
50 group suy đoán không overlap, SHA256 không overlap; pHash đã xem đối chiếu, không xác minh bệnh nhân.
EXIF tất cả identity; bản xây dựng dừng nếu gặp orientation không rõ, không xoay riêng ảnh hoặc nhãn.
Annotations chưa được xác minh completeness/clinical semantics. Val chỉ 40 ảnh, dùng cho cả selection và
threshold nên có nguy cơ overfit. Test lịch sử từng dùng trong dự án; không gọi là test selfie độc lập.
Ảnh test ở bước này chỉ được kiểm file/schema/geometry. Không chạy inference hoặc tuning test.

## Điều kiện chung và ngân sách

Detector đơn tám lớp, không tiling/ensemble/classifier. Input cạnh dài mục tiêu1280, giữ tỉ lệ,
padding theo stride. YOLO train letterbox tensor vuông1280; val batch1 có padding chữ nhật.
Train GT tối đa345 target/ảnh; cap500 ở head, output và evaluator là profile đã chọn từ train.
YOLO26 native end-to-end, nms=False; không thêm NMS. AP score floor0.001, không cắt ở0.5.
Metric primary: pycocotools COCO AP IoU .50:.05:.95, maxDets[1,10,500], lấy đúng precision tensor
area=all,cap500. Output adapter cap500 toàn ảnh; COCO đánh giá tiếp cap mỗi lớp. Báo thêm COCO100
trên cùng predictions. Không gọi dense500 là COCO chuẩn. Lớp không GT là N/A, trung bình trên lớp có GT;
baseline hiện có đủ8 lớp mỗi split. Size bins COCO 32²/96² trên box pixel gốc, không phải sau resize.

YOLO A: COCO pretrained yolo26s.pt, AdamW lr2e-4, weight_decay5e-4, microbatch2, nbs8,
accumulation4 (effective8), AMP, seed42, LR linear cuối0.01, warmup0, workers0 để đơn giản kiểm resume.
Hai epoch pilot giữ cùng lịch2 epoch qua pause/resume; không phải recipe100 epoch đã hội tụ.
Mosaic/mixup/copy-paste tắt; fliplr.5, translate.05, scale.2, HSV .015/.3/.2. Config lưu mọi tham số.
Nếu OOM, giảm microbatch và ghi decision; không âm thầm giảm resolution. Phải đo lại profile khi thêm model.

Ngân sách vòng sau: 5 detector x2 recipe(seed42), recipeB=LR A x0.5, trần100 epoch/patience20;
2 finalist x2 seed43/44 thêm4 run. Không tự gia hạn; best trong2 epoch cuối được đánh dấu.
Giá trị LR thích hợp và pretrained/config của D2–D5 phải khóa ở pilot tương ứng trước P12.
Không được bắt đầu full comparison chỉ từ cấu hình YOLO. Bốn classifier chỉ sau phân tích lỗi:
tối đa8 search+4 seed runs, tối đa3 detector OOF; crop224 và30 epoch/patience6 đề xuất cho nhánh sau.
Không dùng cloud, không tự mở ngân sách; không có deadline hoặc latency budget nghiệp vụ.

## Chọn checkpoint, model và operating point

Trainer dùng AP_primary của evaluator chung làm fitness cho checkpoint và early-stop. Native metric chỉ
phụ trợ. Chọn hai architecture tốt nhất theo recipe val, chạy seed43/44, chọn mean AP cao nhất.
Chênh <=0.01 AP: ưu tiên AP nhóm thấp nhất cao hơn, rồi latency p95 thấp hơn; không coi là ý nghĩa thống kê.
Nhóm acne/melasma/scar là trung bình theo lớp thành viên; mọi nhóm thất bại phải báo rõ.
Checkpoint dùng để triển khai chọn theo val trong architecture thắng. Không ensemble các seed.
Ngưỡng từng lớp max-F1 IoU.5 trên val; hòa chọn ngưỡng cao hơn. Score thô không phải xác suất đúng.
P/R/F1 matching one-to-one theo score giảm dần và đúng lớp; confusion matching hình học class-agnostic,
hàng GT/cột dự đoán, background-background N/A; không suy specificity. FP/ảnh trên cohort có nhãn nguồn.
Pilot chỉ kiểm kỹ thuật, không chọn ngưỡng sản phẩm hoặc winner. Report tại .25 chỉ operating point minh họa.
Classifier chỉ giữ nếu end-to-end macroF1 tăng>=.01, recall từng nhóm giảm<=.02 và phù hợp latency budget;
nếu chưa có budget chỉ báo trade-off. Uncertain/type-hidden phải báo coverage và toàn bộ FN.

## Đo tốc độ, resume và tái lập

Warmup5, batch1,3 repeats, CUDA synchronize; tách forward/model-only và decode/preprocess/postprocess
end-to-end, p50/p95, số ảnh và kích thước thực. Peak allocated/reserved VRAM đi cùng batch1280.
ETA pilot dùng median batch sau5 batch đầu x95 + val; không suy tốc độ model khác từ YOLO.
Mỗi run lưu dataset/split/label/config/code hashes, nguồn pretrained, optimizer/scheduler/scaler/RNG,
PID, command, status, exception, history và checkpoint hashes. Khóa GPU kiểm PID/create_time và compute process.
Resume lưu cả live fp32 weights (khác EMA), optimizer, scheduler, scaler, Python/NumPy/Torch/CUDA/loader RNG.
Không cam kết bitwise equality do iterator/prefetch; thử resume ở process mới từ epoch1 sang epoch2.

Nguồn đã đối chiếu với implementation đang cài Ultralytics8.4.173:
- https://docs.ultralytics.com/tasks/detect/
- https://docs.ultralytics.com/models/yolo26/
- https://github.com/cocodataset/cocoapi/blob/master/PythonAPI/pycocotools/cocoeval.py
Web hiện có thể khác bản đã cài; hành vi chạy theo source package/version đã ghi, không nâng package demo.
'''
    (REPORT/'protocol.md').write_text(protocol,encoding='utf-8')
    decisions=[dict(id='D001',at=now(),decision='Execute stage A P00-P07 only as specified in handoff; no long benchmark'),
               dict(id='D002',at=now(),decision='Author polygon geometry canonical; clip seven boundary boxes only in new dataset'),
               dict(id='D003',at=now(),decision='Keep inherited 190/40/45; phash pairs reviewed without identity claims; group verification unknown'),
               dict(id='D004',at=now(),decision='Dense cap500 based on train max345; explicitly NMS-free YOLO head, raw score floor.001'),
               dict(id='D005',at=now(),decision='YOLO effective batch8, accumulation4, no warmup; two epochs with true process restart; common AP checkpoint'),
               dict(id='D006',at=now(),decision='Source labels retained under uncertainty; no clinical corrections or clean-negative claims')]
    (REPORT/'decisions.jsonl').write_text(''.join(json.dumps(d,ensure_ascii=False)+'\n' for d in decisions),encoding='utf-8')
    write_json(REPORT/'gates/G1.json',dict(at=now(),status='PASS',review_type='self_check_not_independent',
        scope='dataset and stage-A protocol; later architecture-specific recipes remain P08-P11 prerequisites',
        benchmark_sha256=sha(CONFIG/'benchmark.yaml'),protocol_sha256=sha(REPORT/'protocol.md'),
        manifest_sha256=sha(DATA/'manifest.jsonl'),dataset_sha256=build['dataset_sha256'],
        test_evidence='tests_pre_pilot.json',visual_evidence='label_qa.md',code_snapshot=code_snapshot(),
        limitations=['source labels not clinically verified','inferred groups','historical test','small validation']))
    rows=[]
    for i in range(25):
        done=i<7
        rows.append(dict(task_id=f'P{i:02d}',owner='Sol 6.1',self_check_status='PASS' if done else 'PENDING',
            dependencies='see handoff task table',status='DONE' if done else 'IN_PROGRESS' if i==7 else 'NOT_STARTED',
            input_version='skin_multicondition_v1',output_paths=str(REPORT),evidence='G1.json + tests_pre_pilot.json' if done else '',
            blockers='' if i<=7 else 'outside authorized stage A',next_action='two-epoch pilot' if i==7 else 'see handoff',updated_at=now()))
    write_csv(REPORT/'task_board.csv',rows,list(rows[0]))
    print('G1 PASS; stage A protocol frozen.')


if __name__=='__main__':main()
