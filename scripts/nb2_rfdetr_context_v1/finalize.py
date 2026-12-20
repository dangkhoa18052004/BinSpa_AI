"""Finalize a truthful resource-blocked pre-main report, never invent model metrics."""
import ast
import subprocess
from .common import *

def md(name,text): (RF/name).write_text(text.strip()+'\n',encoding='utf8')

def main():
    d=read_json(RF/'dryrun.json');assert d['status']=='RESOURCE_NOT_READY'
    checks=read_json(RF/'training_checks.json');assert checks['status']=='RESOURCE_NOT_READY'
    assert not list(UF.rglob('*.pt')), 'resource-blocked round must have no candidate checkpoint'
    for p in CODE.glob('*.py'):ast.parse(p.read_text('utf8'))
    before=read_json(RF/'environment.json');cfg=read_json(CF/'effective_config.json')
    median=d['median_window_seconds'];train=median*5700;project=d['projected_total_gpu_seconds']
    summary=dict(at=now(),status='RESOURCE_NOT_READY',main_started=False,main_runs=0,completed_main_epochs=0,
        candidate_checkpoint=None,quality_verdict=None,seed=2026,planned_epochs=60,planned_inputs=45600,
        dryrun_windows=d['completed_windows'],dryrun_inputs=8*d['completed_windows'],dryrun_successful_updates=d['successful_updates'],
        dryrun_AMP_skips=d['AMP_skips'],dryrun_EMA_updates=d['completed_windows'],dryrun_seconds=d['elapsed_seconds'],
        measured_window_seconds=median,projected_train_seconds_without_margin=train,projected_round_seconds=project,
        resource_gate='FAIL_GPU_WALL_TIME',budget=LIMITS,disk=storage(),
        CPU_accounting='see cpu_sessions.json; earlier process CPU seconds unmeasured, no exact aggregate claim',
        technical_QA_complete=False,inference_performed=False,threshold_search_performed=False,extra_seed_performed=False)
    write_json(RF/'training_summary.json',summary)
    metrics=dict(at=now(),status='NOT_EVALUATED_RESOURCE_NOT_READY',reason='no main run or EMA60 checkpoint',
        model='RF-DETR Small full+context / NB2-system',S0=None,S3=None,
        recall=None,tiny_recall=None,precision=None,FP_per_image=None,AP50=None,AP50_95=None,macro_F1=None,
        per_class_metrics=None,GT_transitions=None,main_six_classes=None,B0_top500_preservation=None,
        historical_reference_only=dict(C2_2026=read_json(RF/'reference_reproduction.json')['C2_historical']),
        legacy_gate=dict(NB2='NOT_EVALUATED',historical_C2='FAIL held_vs_deployed recall_nodule, 17/32 vs18/32; same-scope held_vs_B0_refit PASS',
            source='reports/c2_ft2_b0_routing_v1/gates.json'),
        quality_classification=None,independent_validation=False,historical45test_used=False)
    write_json(RF/'metrics.json',metrics)
    rows=[dict(model='NB2',class_id=i,label=lab,status='NOT_EVALUATED_RESOURCE_NOT_READY',TP='',FP='',FN='',recall='',precision='',AP50='',AP50_95='') for i,lab in enumerate(LABELS)]
    write_csv(RF/'per_class_metrics.csv',rows,list(rows[0]))
    write_csv(RF/'GT_transitions.csv',[],['image_id','annotation_id','class_id','size','C2_refit_TP','NB2_TP','transition'])
    write_json(RF/'latency.json',dict(status='NOT_MEASURED_NO_EMA60',system_latency_ms=None,VRAM_inference_bytes=None,
        dryrun_training_peak_reserved_bytes=d['peak_reserved_bytes'],note='training update time is NOT detector/system inference latency; old C2 timings are not NB2 latency'))
    write_json(RF/'visual_review.json',dict(status='NOT_APPLICABLE_RESOURCE_STOP',panels=[],directly_viewed=False,reason='no candidate predictions; no error panel can be produced honestly'))
    # Freeze the prepared design and executed evidence with an explicit closed gate.
    inputs={p.relative_to(ROOT).as_posix():sha(p) for p in sorted(CF.glob('*')) if p.is_file()}
    code={p.relative_to(ROOT).as_posix():sha(p) for p in sorted(CODE.glob('*.py'))}
    protocol=dict(at=now(),version=VERSION,status='PREMAIN_RESOURCE_BLOCKED',execution_ready=False,main_started=False,
        effective_config_sha256=sha(CF/'effective_config.json'),configuration=cfg,input_hashes=inputs,code_hashes=code,
        inherited_input_hashes=read_json(RF/'protected_files.json')['hashes'],
        package_source_hashes=before['package_files'],packages=before['packages'],init_sha256=sha(INIT),
        planned_only_checkpoint='runs/nb2_rfdetr_context_v1/train/final_EMA.pt (absent)',
        resource_measurement_sha256=sha(RF/'dryrun.json'),QA_sha256=sha(RF/'training_checks.json'),
        fixed_B0_fold_thresholds=read_json(RF/'reference_reproduction.json')['fixed_B0_thresholds'],
        unimplemented_or_unvalidated=['main orchestrator and recovery orchestration','runtime accumulation equivalence','EMA checkpoint reload','resume equivalence','new detector inference and postprocessor QA','constrained six-threshold search execution','decision evaluation'],
        stop='do not launch main; no resolution/epoch/recipe reduction; no further seed/experiment',
        evidence_status='frozen preflight design and resource stop, NOT a training-ready certification')
    protocol['protocol_sha256']=digest(protocol)
    write_json(RF/'protocol_lock.json',protocol)
    md('FINAL_REPORT.md',f'''# nb2_rfdetr_context_v1 — RESOURCE_NOT_READY

Ngày 22/11/2026 (Asia/Saigon). **Dừng trước main vì dự kiến vượt ngân sách GPU 6 giờ.** Không có checkpoint ứng viên, metric RF-DETR/NB2 hay kết luận kiến trúc. Không giảm resolution, epoch hoặc đổi recipe để chạy tiếp.

## Bằng chứng tài nguyên

| Nội dung | Kết quả |
|---|---:|
| Dry-run kỹ thuật | 12 bước × 8 input = 96 input train |
| Cập nhật tham số thành công / AMP skip | 10 / 2 |
| EMA update theo semantics lịch sử | 12 (gồm 2 lần skip) |
| Loss hữu hạn | 12/12 bước |
| Trung vị bước 6–12, gồm data + forward/backward + update | {median:.3f} s |
| Train 5.700 bước, chưa cộng dự phòng | {train/3600:.2f} giờ |
| Toàn vòng: train × 1,15 + 1.800 s dự phòng đánh giá/QA + dry-run | {project/3600:.2f} giờ |
| Trần GPU toàn vòng | 6 giờ |
| Thời gian phiên dry-run thực tế | {d['elapsed_seconds']:.2f} s |
| Peak CUDA reserved của tiến trình train | {d['peak_reserved_bytes']/2**30:.3f} GiB |

`dryrun.json` và `runs/nb2_rfdetr_context_v1/dryrun_steps.jsonl` lưu phép đo. Dừng sau 12 bước theo kiểm tra ngân sách đã viết trước dry-run; không chạy đủ mục tiêu tối đa 50 bước. Hai AMP overflow ở đầu giảm scale 65536 → 16384; 10 cập nhật thành công có loss/grad norm hữu hạn. Đây là kỹ thuật, không dùng metric val để chọn cấu hình.

Đây là dự toán thời gian phiên GPU end-to-end theo quy ước ledger dự án, không phải tổng CUDA kernel time hay cam kết trên phần cứng khác. Môi trường đang có ứng dụng người dùng dùng GPU (ghi `environment.json`), không dừng hay sửa chúng. RAM khả dụng lúc kiểm tra khoảng 6,60 GiB; cache view giới hạn 2 GiB thay cho FT2 8 GiB, chỉ thay I/O, không thay pixel/nhãn/thứ tự/augmentation. Chưa tách thời gian I/O/Hungarian/GPU, chưa benchmark cache nóng toàn pool, nên không quy nguyên nhân chậm cho riêng kiến trúc hay ứng dụng nào. SciPy CPU assignment được package dùng vì không có Triton assignment trên máy này.

CPU đo riêng cho bước hoàn thiện có trong `cpu_sessions.json`. CPU process-time của chuẩn bị/dry-run trước đó chưa được instrument; không báo một con số CPU toàn vòng giả hoặc xác nhận chính xác đã hạch toán đủ CPU. Dung lượng mới khoảng 25 MiB, ổ E còn khoảng 86 GiB lúc dừng; `training_summary.json`/`evidence_inventory.json` lưu byte thực tế. Không có file weight dry-run lưu xuống đĩa.

## Đã chuẩn bị và kiểm tra

- Không tìm thấy RF-DETR full + shifted-context tương đương: các manifest RF-DETR cũ và harness dùng 190 ảnh full, permutation theo epoch; FT2/C2 dùng YOLO. `history_audit.json` lưu manifest và bằng chứng nguồn. Không train lại lineage cũ.
- Sao chép nguyên byte pool 1.585 view (190 full + 931 P0 + 464 shift) và lịch 45.600 input của FT2 seed 2026; SHA lần lượt `36dd87d34712…` / `92d7b0a488b6…`. Mỗi parent/epoch đúng 4 slot, đủ 60 epoch; giữ fallback của parent 276. Hash 190 ảnh nguồn và file train/val được kiểm tra. Tất cả 8 lớp giữ nguyên.
- Khởi tạo COCO RF-DETR Small đúng SHA `d81979a9213a2109345158ce9232668df4c1ae52e9b8db3f2ec0a8cbad959b33`. Package hiện có rfdetr 1.12.0; không nâng cấp môi trường.
- Adapter mới kế thừa adapter lịch sử, chỉ reset head phân lớp sau official load: canonical 0..7, head 9 logits, logit 8 chỉ là negative không có target và bỏ trước top-k. Linear weight theo constructor, bias prior .01; cùng head khởi tạo cho 13 encoder group. Không diễn giải các hàng COCO thành lớp da. Backbone và head box giữ từ COCO. Diff lưu `adapter_diff.patch`; optimizer/loss/LR/EMA không lấy từ YOLO.
- RF-DETR recipe A: AdamW LR 1e-4, encoder 1,5e-4, WD 1e-4; layer decay .8, component decay .7, clip .1, EMA .993/tau100, LR constant. Effective batch 2×4=8. Loss native chuẩn hóa GT mỗi microbatch, chia accumulation 4 đúng một lần; không phải loss E2E của YOLO và không tương đương chuẩn hóa theo GT của batch8 gộp. EMA lịch sử cập nhật sau mọi lần gọi kể cả AMP skip; log tách successful/skip.
- CPU QA hình học: 3 view full/P0/shift đối chiếu pixel, box, class và metadata; conversion xyxy↔normalized cxcywh PASS. Dùng chính `Inputs`/`augment` FT2 đã dùng: affine/fallback chỉ full, context không affine; HSV/flip cùng seed.
- Query giới hạn 300 box/view lúc inference; train 13 nhóm ×300, giới hạn từng nhóm vẫn 300. Native top500 là cặp query×class từ 300×8 logits hợp lệ, không tương đương YOLO cap2000. Có full_275 345 GT và full_276 319 GT; 300 slot trong lịch vượt 300 GT (gồm fallback). Không tăng query.
- Ghép lại C2 từ **raw** FT2/B0 bằng routing lịch sử + NMS .70 + cap2000 + top500: prediction khớp chính xác 40/40 ảnh. Ngưỡng historical cho S0 tái lập 1962 TP / 2306 FP; S3 1802 TP / 2099 FP. Fold fit35/held5 và hai threshold B0/fold đã ghi. Chưa refit threshold sáu lớp vì không có ứng viên mới.

## Chưa hoàn tất

Resource gate hỏng trước main. Accumulation numerical equivalence, EMA export/reload, full-state resume continuation, RF-DETR runtime postprocess/padding, main orchestrator và evaluator mới **chưa được chứng nhận**. `qa.py`/`engine.py` là code chuẩn bị; không được coi là đã pass vì đã có file. `training_checks.json` ghi từng trạng thái. Protocol/config/hash được đóng băng với `execution_ready=false`, không phải chứng nhận sẵn sàng train.

Chưa train main, inference ứng viên, tìm threshold, chấm AP/held, tạo GT transitions hay panel lỗi. Các JSON/CSV đầu ra thể hiện NOT_EVALUATED/null hoặc header rỗng, không dùng số 0 giả làm kết quả. Không xem panel trực tiếp.

## Protocol dự kiến đã ghi trước mọi metric ứng viên

Chỉ EMA cuối epoch60; một main seed2026 sạch từ COCO, không dùng dry-run. Full + cửa sổ1920 overlap25%, RF-DETR FP32 không TF32; pad114 dưới/phải lên /32, mask false như adapter cũ. B0 giữ FP16 fused P0 lịch sử. Remap/clip, routing classes0/1/2/3/5/6 từ RF-DETR và4/7 từ B0, NMS theo lớp .70, cap2000/top500 chung. Cần đo latency hai detector mới; không tái gắn latency C2.

Phép so hệ thống fit sáu threshold cho **cả** NB2 và C2 đối chứng, giữ classes4/7 theo C2 historical từng fold; cùng Objective/grid/6 starts×6 rounds/budget≤21000/ties. Fit35/held5×8, S0 val40; S3 bỏ155/86 khỏi held, không refit. RawB0 giữ nguyên không chứng minh outputB0 giữ nguyên vì cạnh tranh top500. Chưa có dữ liệu NB2 để kiểm ảnh hưởng này.

Ma trận có thứ tự loại trừ nhau trong `effective_config.json`: lỗi kỹ thuật thực tế; resource không đủ; PROMISING nếu toàn bộ tiêu chí +0,01 recall/+0,02 tiny, precision/FP/AP không xấu, guard4/7/sáu lớp và hướng S3 đạt; TRADEOFF nếu còn cải thiện một phần; NO_IMPROVEMENT nếu không. Quy tắc bảo thủ còn yêu cầu đạt các guard với C2 historical để đề xuất thay thế. Lần này dừng ở RESOURCE_NOT_READY, không kích hoạt nhánh chất lượng.

Legacy C2 historical giữ **FAIL** ở held_vs_deployed do nodule17/32 so18/32; held_vs_B0_refit cùng scope PASS. NB2 legacy gate chưa đánh giá; không thay số lịch sử.

## Trả lời 5 câu hỏi

1. **RF-DETR full+context có giúp sáu lớp chính?** Chưa xác định; không có EMA60/metric mới.
2. **Tăng recall/tiny mà không tăng FP hoặc giảm precision?** Chưa kiểm được.
3. **B0 giữ nodule/hypertrophic trong hệ thống mới?** Chưa kiểm được tác động top500 mới; C2 cũ được tái lập, không thay B0.
4. **Chi phí hai detector hợp lý so C2?** Chưa đo latency NB2; riêng dự toán train trên trạng thái máy hiện tại đã vượt ngân sách. Không dùng tốc độ train để suy ra latency.
5. **Đủ tín hiệu xác nhận seed khác?** Chưa có tín hiệu chất lượng; không đề xuất/chạy seed xác nhận ở vòng này.

Giữ B0 serving và C2 nghiên cứu. Không test45, deploy, sửa API/demo, commit/push hay mở thí nghiệm tiếp. Đây vẫn là nghiên cứu theo nhãn hiện tại, không phải xác nhận độc lập, lâm sàng hay hiệu quả trên selfie. Resource stop không phủ định RF-DETR hoặc kiến trúc khác.
''')
    md('NEXT_ACTION.md',f'''# Trạng thái bàn giao

**RESOURCE_NOT_READY — dừng trước main.** Đã dùng {d['elapsed_seconds']:.2f} s phiên GPU kỹ thuật; dự toán {project/3600:.2f} giờ >6 giờ. Main0, epoch0, chưa có model ứng viên.

Không tự chạy thêm, không giảm1280/60 epoch/recipe, không thêm seed. Giữ B0/C2.

Nếu sau này có chỉ đạo riêng để tiếp tục, cần xác lập điều kiện tài nguyên phù hợp rồi đo lại cùng cấu hình; hoàn tất QA accumulation/EMA/reload/resume và implementation main/evaluation trước khi chứng nhận sẵn sàng. Muốn giữ trần6h theo estimator hiện tại cần trung vị xấp xỉ3,0 s/bước8 input (hiện5,54 s). Không coi đây là cam kết đạt được chỉ bằng đóng ứng dụng; chưa đo phân rã nguyên nhân.

Không có cơ sở chọn seed xác nhận, kết luận recipe tốt/xấu hay thay serving.
''')
    md('MODEL_CARD.md','''# RF-DETR Small full+context NB2 — chưa có model

Status: RESOURCE_NOT_READY; checkpoint: không tồn tại; main: chưa chạy. Không dùng model trong sản phẩm.

Thiết kế: COCO RF-DETR Small, seed2026, canonical8 lớp, 1280, pool FT2 shifted_context_v1/train190, 60 epoch/45.600 input. Phạm vi hệ thống RF-DETR classes0,1,2,3,5,6 + B0 classes4,7.

Head phân lớp được reset theo constructor thay vì gán COCO→da; head9 logits, target0..7, logit8 negative bỏ ở inference. Query300/view, native top500 query/class pairs; không ngang YOLO cap2000. Xem initialization_report.json và effective_config.json.

Chỉ có dry-run kỹ thuật96 input, 10 update thành công/2 AMP skip; không lưu weight ứng viên. Chưa có recall/precision/AP, hiệu quả tiny, latency hay bảo toàn B0 trong top500 mới. Không khẳng định chất lượng trên selfie, dữ liệu độc lập hay lâm sàng. Val40 đã dùng phát triển nhiều vòng; S3 không phải test độc lập.
''')
    md('RUNBOOK.md','''# Runbook — vòng đã dừng trước main

Làm việc tại E:\\Project\\BinSpa_AI. Interpreter giữ nguyên `.cache/skin_multicondition_v1/envs/rfdetr/Scripts/python.exe`. Không nâng cấp package.

Các lệnh **đã chạy** (lịch sử, không phải yêu cầu tự chạy lại):

```powershell
& '.cache/skin_multicondition_v1/envs/rfdetr/Scripts/python.exe' -m scripts.nb2_rfdetr_context_v1.prepare
& '.cache/skin_multicondition_v1/envs/rfdetr/Scripts/python.exe' -m scripts.nb2_rfdetr_context_v1.dryrun
& '.cache/skin_multicondition_v1/envs/rfdetr/Scripts/python.exe' -m scripts.nb2_rfdetr_context_v1.preflight_checks
& '.cache/skin_multicondition_v1/envs/rfdetr/Scripts/python.exe' -m scripts.nb2_rfdetr_context_v1.finalize
```

Thứ tự thực thi: inventory/hash dữ liệu+COCO+package → recipe đề xuất → dry-run tối đa50 bước → kiểm projection từ bước12 → RESOURCE_NOT_READY sau12 → CPU geometry/cache parity → đóng báo cáo. Không dùng metric val để chỉnh recipe. C2 historical tái lập từ cache; không inference ảnh val.

prepare/dryrun có guard chống ghi đè/chạy lặp; không bypass guard. qa.py chỉ cho chạy khi resource measurement PASS, nên vòng này không chạy. Engine có atomic full-state checkpoint, restore và RNG/sampler/counters nhưng resume chưa runtime-verified. Chưa có main/evaluation CLI được chứng nhận; không chạy engine thủ công để vượt gate.

Ngắt run main tương lai chỉ được resume cùng run từ snapshot đủ live/EMA/AdamW/scheduler/scaler/RNG/position/counters/hash; checkpoint trung gian chỉ cho phục hồi, không chấm. Không có checkpoint nào của vòng này để resume.

Xem protocol_lock.json: PREMAIN_RESOURCE_BLOCKED, execution_ready=false. Hash canonical protocol được tính trên JSON sort_keys/separators(',',':') trước khi thêm trường protocol_sha256. Không chỉnh lock sau kết quả. File evidence_inventory.json có hash các artifact và dẫn nguồn nguồn cũ; self-hash không được đưa vào inventory.

Để kiểm tra lại bằng chứng CPU đọc-only, có thể gọi protected_check trong common; không có nhu cầu chạy thêm GPU, threshold search, seed, test45 hoặc serving.
''')
    write_json(RF/'protected_check_final.json',dict(at=now(),**protected_check(),RFDETR_package_sources='UNCHANGED (verified by preflight_checks)',raw_cache_files=80))
    new_status=subprocess.check_output(['git','status','--short'],cwd=ROOT,text=True)
    old_lines=set(before['git_status'].splitlines());new_lines=set(new_status.splitlines())
    diff=sorted(new_lines-old_lines)
    assert all(VERSION in line for line in diff),diff
    write_json(RF/'scope_check.json',dict(at=now(),git_status=new_status,added_status_lines=diff,tracked_user_files_unchanged=snapshot()==read_json(RF/'protected_files.json')['user_modified'],
        main_checkpoint_count=0,no_main=True,no_inference=True,no_test45=True,no_commit_push=True))
    evidence={}
    for base in (CF,RF,UF,CODE):
        for p in sorted(base.rglob('*')):
            if p.is_file() and '__pycache__' not in p.parts and p.name!='evidence_inventory.json':
                evidence[p.relative_to(ROOT).as_posix()]=dict(sha256=sha(p),bytes=p.stat().st_size)
    write_json(RF/'evidence_inventory.json',dict(at=now(),status='RESOURCE_NOT_READY',artifacts=evidence,disk=storage(),
        baseline_protection='protected_files.json and protected_check_final.json',
        missing_by_design=['EMA60 checkpoint','NB2 predictions','new metrics','new latency','GT transitions','error panels'],
        direct_visual_review=False,no_quality_verdict=True,
        post_measurement_code_changes=['dryrun.py duplicate-run guard only; no measured numerical code change','CPU completion checks and report finalizer added'],
        citations=before['upstream']))
    print('FINALIZED RESOURCE_NOT_READY',storage(),flush=True)

if __name__=='__main__':main()
