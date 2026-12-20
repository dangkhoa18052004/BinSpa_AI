"""Evidence-driven stage-A closeout. Refuses PASS if integrity/tests/pilot checks fail."""
import argparse
import csv
import json
from pathlib import Path
import torch

from .common import (ROOT, DATA, REPORT, CONFIG, RUNS, LABELS, now, sha, read_json, read_jsonl,
                     write_json, write_csv, jsonl, code_snapshot, command)
from .data.build import verify_exports


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-id',required=True)
    a=p.parse_args()
    run=RUNS/a.run_id
    manifest=read_json(run/'run_manifest.json')
    assert manifest['status']=='COMPLETE' and manifest['actual_epochs']==2
    tests=command([str(ROOT/'venv/Scripts/python.exe'),'-m','unittest','discover','-s','tests/skin_multicondition_v1','-v'])
    write_json(REPORT/'tests_final.json',tests)
    assert tests['exit_code']==0,tests
    build=read_json(DATA/'build.json')
    changed_dataset=[f for f,h in build['files'].items() if sha(DATA/f)!=h]
    assert not changed_dataset,changed_dataset
    records=read_jsonl(DATA/'manifest.jsonl')
    required=read_json(CONFIG/'data_schema.json')['required']
    for r in records:
        assert set(required)<=r.keys()
    changed_sources=[r['image_id'] for r in records if sha(ROOT/r['source_path'])!=r['sha256'] or sha(ROOT/r['annotation_path'])!=r['annotation_sha256']]
    assert not changed_sources,changed_sources
    protected=read_json(REPORT/'environment.json')['protected_hashes']
    changed_existing=[f for f,h in protected.items() if sha(ROOT/f)!=h]
    assert not changed_existing,changed_existing
    assert sha(CONFIG/'benchmark.yaml')==manifest['benchmark_sha256']
    checks=verify_exports()
    rows=list(csv.DictReader((run/'results.csv').open(encoding='utf-8-sig')))
    assert [int(r['epoch']) for r in rows]==[1,2]
    for r in rows:
        for k,v in r.items():
            if 'loss' in k:assert 0<=float(v)<float('inf')
    resume=read_json(run/'resume_evidence.json')
    assert resume['start_epoch_zero_based']==1 and resume['optimizer_state_entries']>0
    assert resume['live_model_restored'] and resume['scaler_enabled']
    checkpoint=torch.load(run/'weights/resume.pt',map_location='cpu',weights_only=False)
    assert checkpoint['epoch']==1 and checkpoint['optimizer']['state'] and checkpoint['scheduler'] and checkpoint['rng']
    assert list(checkpoint['model'].names.values())==LABELS
    actual_steps=sorted({float(s['step']) for s in checkpoint['optimizer']['state'].values() if 'step' in s})
    best=torch.load(run/'weights/best.pt',map_location='cpu',weights_only=False)
    assert best['epoch']+1==manifest['best_epoch']==2
    epoch_metrics=[read_json(run/f'val_epoch_{i}.json')['AP50_95'] for i in (1,2)]
    assert epoch_metrics[1]>epoch_metrics[0]
    latency=read_json(REPORT/'pilot/latency.json')
    replay=read_json(REPORT/'pilot/validation_replay.json')
    assert latency['save_load_parity']['passed'] and latency['model_only']['n']==120
    assert latency['checkpoint_sha256']==replay['checkpoint_sha256']==sha(run/'weights/best.pt')
    replay_dir=Path(replay['artifact_dir'])
    metrics=read_json(replay_dir/'metrics.json')
    predictions=read_jsonl(replay_dir/'predictions.jsonl')
    assert all(s[2]>1280 or s[3]>1280 for s in replay['input_shapes']), 'native val pad .5 must be explicit'
    assert len(predictions)==40
    jsonl(REPORT/'pilot/sample_outputs.jsonl',predictions[:3])
    geometry=read_jsonl(run/'validation_geometry_snapshot.jsonl')
    rejected=[dict(image_id=r['image_id'],**b) for r in geometry for b in r.get('rejected_predictions',[])]
    write_json(REPORT/'pilot/rejected_geometry.json',rejected)
    original=torch.load(ROOT/'models/phase1/pretrained/yolo26s.pt',map_location='cpu',weights_only=False)
    verification=read_json(REPORT/'pretrained_verification.json')
    assert verification['match']
    write_json(REPORT/'pretrained_metadata.json',dict(verification=verification,version=original['version'],
        date=original['date'],epoch=original['epoch'],train_args=original['train_args'],
        note='Official checkpoint is COCO-finetuned. Its parent model name contains objv1; complete upstream pretraining history is not independently verified. Not an architecture-only controlled initialization.'))
    snapshot=command(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader'])
    assert snapshot['exit_code']==0
    assert not (RUNS/'gpu.lock').exists()
    write_json(REPORT/'integrity_final.json',dict(at=now(),dataset_checks=checks,changed_dataset_files=changed_dataset,
        changed_source_records=changed_sources,changed_existing_files=changed_existing,protected_files=len(protected),
        raw_source_records_verified=len(records),optimizer_steps_after_resume=actual_steps,
        gpu_process_snapshot=snapshot,code_snapshot=code_snapshot()))
    decisions=[
        ('D007','Technical retry: reject and log non-positive area boxes after inverse resize/clip; valid predictions unchanged. Failed epoch retained in run exceptions and pilot_resume.log.'),
        ('D008','Use full-precision shared AP for fitness, bypass native validator five-decimal rounding. Epoch1 stored AP .00631497797; rounding did not affect selected epoch2.'),
        ('D009','Observed native val padding .5 stride and predict minimal stride padding differ. Preserve both named metrics; checkpoint selection and replay use native validation profile. Do not substitute predict AP.'),
        ('D010','Official pretrained SHA256 verified against release. Parent metadata contains objv1; do not claim pretraining COCO-only or isolate architecture effect.'),
        ('D011','Resume restored live weights/optimizer/scheduler/scaler/RNG at epoch boundary. Framework resets gradient accumulation cadence and does not restore pending microbatch gradients; not bitwise equivalent to uninterrupted training.'),
        ('D012','Self-check caught first standalone replay using default square input, not native rectangular validation. Kept square artifact separately; enforced rect=True, added regression test and repeated replay. Final report uses validation_replay_rect only.'),
    ]
    previous_ids={d['id'] for d in read_jsonl(REPORT/'decisions.jsonl')}
    with (REPORT/'decisions.jsonl').open('a',encoding='utf-8') as f:
        for id_,decision in decisions:
            if id_ not in previous_ids:f.write(json.dumps(dict(id=id_,at=now(),decision=decision),ensure_ascii=False)+'\n')
    write_json(REPORT/'gates/G2.json',dict(at=now(),status='PASS',review_type='self_check_not_independent',
        run_id=a.run_id,checks={'finite_losses':True,'eight_class_mapping':True,'GPU_fits':True,
        'optimizer_scaler_scheduler_resume':True,'save_load_parity':True,'common_evaluator_tests':True,
        'validation_export_40_images':True,'checkpoint_hash_verified':True},
        limitations=['Two-epoch technical pilot, not clinical performance','Resume not bitwise-equivalent; pending microbatch gradients not restored',
                     'Validation native padding differs from standalone predict; metrics explicitly separated'],
        code_snapshot=code_snapshot(),evidence=['tests_final.json','integrity_final.json','pilot/yolo26s.json','pilot/latency.json','pilot/validation_replay.json']))
    evidence={
        0:('environment.json; preflight.md','integrity_final.json'),
        1:('configs/skin_multicondition_v1/{scope.json,labels.yaml,data_schema.json}','eight-class adapter tests'),
        2:('data_audit.json; annotation_issues.csv; source_register.csv','276 source records checked'),
        3:('datasets/skin_multicondition_v1/; dataset_build.json','verify_exports; integrity_final.json'),
        4:('label_qa/; label_qa.md','40 regions; 5 dedup pairs; 14 technical issue panels viewed'),
        5:('protocol.md; benchmark.yaml; decisions.jsonl','gates/G1.json; observed profiles in validation_replay.json'),
        6:('scripts/skin_multicondition_v1/{evaluation,adapters}/','tests_final.json'),
        7:('pilot/yolo26s.json; runs/'+a.run_id,'gates/G2.json; failed attempt retained'),
    }
    board=list(csv.DictReader((REPORT/'task_board.csv').open(encoding='utf-8')))
    for i,row in enumerate(board):
        if i<=7:
            row.update(status='DONE',self_check_status='PASS_WITH_DOCUMENTED_LIMITATIONS',
                       output_paths=evidence[i][0],evidence=evidence[i][1],blockers='',next_action='P08-P11 in next authorized stage',updated_at=now())
    write_csv(REPORT/'task_board.csv',board,list(board[0]))
    train_peak=max(t['peak_reserved_gb'] for t in manifest['timings'])
    eta=manifest['eta']
    table='\n'.join(f"| {n} | {metrics['per_class'][n]['gt']} | {metrics['per_class'][n]['AP50_95']:.6f} | {metrics['per_class'][n]['AP50']:.6f} |" for n in LABELS)
    report=f'''# Bàn giao đợt A — skin_multicondition_v1

Thời điểm: {now()}. Đã hoàn thành **P00–P07**, G1/G2 **PASS có giới hạn được ghi**.
Đây là tự kiểm tra của agent, không phải review độc lập. P08–P24 chưa thực hiện trong đợt này.
Serving hiện tại, dữ liệu nguồn và thay đổi chưa commit được bảo toàn; kiểm hash {len(protected)} file hiện hữu.

## Dữ liệu và artifact

Nguồn tác giả 276 ảnh/31.777 polygon. Baseline **275 ảnh, 29.624 target box**, train190/val40/test45.
ID40 ngoài baseline. Tám lớp đều có GT trong mỗi split. 50 group suy đoán không overlap; không xác nhận bệnh nhân.
7 polygon vượt biên được clip trong export; 7 sai khác mirror >1px được giải thích ở cùng vùng mép ảnh.
5 cặp pHash đã xem; không có bằng chứng trùng ảnh qua split. Nhãn chuyên môn vẫn giữ nguồn, chưa xác minh.
YOLO/COCO round-trip sai số tọa độ lớn nhất {checks['max_coordinate_error_pixels']:.3g}px; không mất ảnh/box.

| Task | Kết quả | Artifact chính |
|---|---|---|
| P00–P01 | DONE | environment.json, preflight.md, configs/skin_multicondition_v1/ |
| P02–P04 | DONE | data_audit.json, dataset_build.json, label_qa.md, manifest và exports |
| P05–P06 | DONE | protocol.md, benchmark.yaml, evaluator, YOLO adapter, tests_final.json |
| P07 | DONE | pilot/yolo26s.json, G2.json, checkpoint/log/validation output |
| P08–P24 | NOT_STARTED | task_board.csv; ngoài phạm vi đợt A |

Dataset hash: `{build['dataset_sha256']}`. Run: `{a.run_id}`.
Checkpoint được chọn trong pilot: epoch{manifest['best_epoch']}, `{run.relative_to(ROOT).as_posix()}/weights/best.pt`.
Không phải model được chọn cho sản phẩm và chưa thay serving.

## Kiểm chứng

Lệnh `venv/Scripts/python.exe -m unittest discover -s tests/skin_multicondition_v1 -v` exit0;
kết quả đầy đủ trong tests_final.json. Kiểm polygon, clip, round-trip thực, split/group/hash leakage,
ID nền/8 lớp, inverse padding ngang/dọc, perfect/wrong/duplicate/missing/empty box, lớp không GT,
AP cap500 vs100 và đối chiếu trực tiếp COCO summarize100, threshold tie/val-only, GPU lock/PID reuse.
Head thật với1000 anchors trả500 detections trong test, không bị cắt ngầm ở300.
Source ảnh+annotation cả276 record và tất cả file dữ liệu đóng băng được kiểm hash sau pilot.

AMP kiểm tra thật đã đạt. Hai epoch loss hữu hạn; process mới bắt đầu đúng epoch2 và khôi phục
{resume['optimizer_state_entries']} optimizer state entries, scaler, scheduler và RNG.
Optimizer step ở checkpoint cuối: {actual_steps}. Tải lại checkpoint trên3 ảnh: sai khác số tối đa
{latency['save_load_parity']['max_numeric_delta']}, đã đạt. Xuất/chấm40 ảnh val; không inference test.

Lượt resume đầu thất bại khi evaluator gặp box cao0 ở mép ảnh. Đã sửa adapter ghi rejected_predictions,
thêm test và chạy lại epoch2 từ snapshot epoch1. Có {len(rejected)} box suy biến trong validation train sau sửa.
Giữ traceback trong run_manifest.exceptions và log pilot_resume.log; không giấu lượt lỗi.

## GPU, tốc độ và ETA

Train1280, microbatch2, accumulation4, effective batch8, AMP. Peak allocated
{max(t['peak_allocated_gb'] for t in manifest['timings']):.3f} GiB; peak reserved **{train_peak:.3f} GiB**.
Median batch ổn định epoch2 {manifest['timings'][-1]['steady_train_seconds_per_batch']:.3f}s;
validation gồm evaluator {manifest['timings'][-1]['validation_seconds']:.2f}s.
ETA sơ bộ **{eta['estimated_epoch_seconds']:.1f}s/epoch; {eta['ceiling100_epochs_hours']:.2f} giờ/100epoch;
{eta['two_yolo_recipes_hours']:.2f} giờ/2 recipe YOLO**, chưa tính init/checkpoint IO/thermal drift.
Không suy ETA bốn model khác từ YOLO; cần pilot riêng. Không có full train đang chạy.

Latency batch1, warmup5,40 val x3=120 lượt, CUDA synchronize: forward p50/p95
{latency['model_only']['p50_ms']:.1f}/{latency['model_only']['p95_ms']:.1f}ms; end-to-end
{latency['end_to_end']['p50_ms']:.1f}/{latency['end_to_end']['p95_ms']:.1f}ms.
End-to-end gồm đọc ảnh/EXIF/RGB/preprocess/postprocess, chưa có HTTP/UI.
GPU process cuối phiên là snapshot trong integrity_final.json; khóa pilot đã giải phóng.

## Điểm pilot — chỉ chứng minh đường chạy

AP chọn checkpoint trên EMA trong train, cap500: epoch1={epoch_metrics[0]:.6f}, epoch2={epoch_metrics[1]:.6f}.
Chấm lại checkpoint đã serialize, đúng native validation profile: **AP50–95={metrics['AP_primary']:.6f}**,
AP50={metrics['dense']['AP50']:.6f}. COCO maxDets100 bổ sung: {metrics['coco_maxDets100']['AP50_95']:.6f}.
Tensor val thực: `{replay['input_shapes']}`; ảnh resize cạnh dài1280 rồi padding thêm theo stride.
Predict độc lập dùng padding tối thiểu `{latency['input_shapes']}`, AP={manifest['val_metrics']['AP_primary']:.6f},
lưu riêng ở val_metrics.json. **Không trộn hai profile**. Checkpoint nửa chính xác/fusion cũng có thể gây sai khác số
so EMA fp32 autocast. Benchmark sau phải duy trì profile validation đã khóa; serving sau này phải chấm đúng profile dùng.

| Lớp | GT val | AP50–95 replay | AP50 replay |
|---|---:|---:|---:|
{table}

Điểm thấp sau2 epoch là dự kiến của pilot ngắn, không dùng để xếp kiến trúc hoặc chọn ngưỡng sản phẩm.
Một số lớp chưa có dự đoán hữu ích; không coi train thành công là đã giải quyết tám lớp.

## Giới hạn và bước tiếp

- Label completeness/taxonomy nguồn chưa được chuyên gia kiểm lại. Một số vùng nhỏ/mờ/nhãn melasma,pustule
  cần xem chuyên môn; không tự đổi nhãn. Không chứng minh chất lượng selfie thực hoặc độ chính xác khách hàng.
- Resume có optimizer/scheduler/scaler/live weights/RNG, không phải chỉ fine-tune weights. Tuy vậy framework
  reset cadence tích lũy gradient và không giữ gradient3 microbatch dư cuối epoch1; loader cũng được tạo lại.
  Đây là continuation ở ranh giới epoch, **không cam kết tương đương từng bit với chạy liên tục**.
- Checkpoint official hash khớp. Metadata parent có tên objv1; không xác minh đầy đủ pretraining upstream,
  không tuyên bố chỉ COCO hoặc so sánh cô lập kiến trúc.
- Val40 nhỏ; test lịch sử không độc lập mới; chưa có ngưỡng hoặc bundle triển khai.

Bước tiếp theo theo kế hoạch: **P08–P11**, adapter/pilot RT-DETRv2-S, RF-DETR Small,
Faster R-CNN ResNet50-FPN v2 và DSDH bbox-only. Khóa recipe/provenance của từng model trước P12;
giữ mỗi lần một GPU job. Chưa khởi chạy benchmark dài hoặc classifier có điều kiện.
'''
    (REPORT/'STAGE_A_REPORT.md').write_text(report,encoding='utf-8')
    review='''# Tự kiểm tra P00–P07 (không phải review độc lập)

| Severity | Phát hiện / bằng chứng | Xử lý / tiêu chí kiểm lại |
|---|---|---|
| High, resolved | Box sau clip có chiều cao0; run_manifest.exceptions, pilot_resume.log | canonical_record ghi rejected_predictions; test_collapsed_clipped_box_logged_not_emitted; retry/replay thành công |
| Medium, resolved | BaseValidator làm tròn fitness5 chữ số | CommonTrainer.validate lấy AP precision đầy đủ; best epoch2 khớp epoch metrics |
| Medium, resolved | Lần replay đầu dùng square mặc định thay vì rect của trainer | Lưu riêng validation_replay_square.json; CommonValidator buộc rect=True; regression test và validation_replay_rect đạt |
| Medium, documented | Native val pad.5 khác predict minimal pad; pilot/validation_replay.json vs latency.json | Khóa/nêu riêng profile và metric; selection dùng native val; không thay bằng predict AP |
| Medium, documented | Resume framework reset pending accumulation và iterator | Lưu live weights/optimizer/scheduler/scaler/RNG; ghi không bitwise-equivalent; kiểm start_epoch1 zero-based và optimizer state366 |
| Medium, source limitation | 5 pHash pairs; group không được xác minh | Xem ảnh so sánh nội dung, không suy danh tính; giữ inferred group, không gọi subject-independent |
| Medium, source limitation | Label trust/completeness và vài vùng mơ hồ | Giữ source label, specialist_review.json; không tự sửa chuyên môn hoặc khẳng định da sạch |
| Low, resolved | Nguồn polygon vượt biên ở7 annotation | Clip chỉ bản dẫn xuất, giữ raw polygon; roundtrip đạt, nguồn unchanged |
| Low, documented | Metadata upstream pretrained parent objv1 | So SHA256 release, lưu train_args; không khẳng định pretraining identical giữa model |

Không có lỗi kỹ thuật còn chặn đợt A. G1/G2 PASS trong phạm vi pilot, kèm các giới hạn trên.
Không suy G3/G4/G5 hoặc readiness sản phẩm. Bằng chứng thực nghiệm tại tests_final.json,
integrity_final.json, pilot/, run_manifest.json và checkpoint. Source chưa được chuyên gia xác minh.
'''
    (REPORT/'SELF_REVIEW.md').write_text(review,encoding='utf-8')
    print(json.dumps(dict(G1='PASS',G2='PASS_WITH_LIMITATIONS',report=str(REPORT/'STAGE_A_REPORT.md'),
                          train_peak_reserved_gb=train_peak,eta100_hours=eta['ceiling100_epochs_hours'],
                          AP_primary_replay=metrics['AP_primary'],gpu_processes=snapshot['stdout']),indent=2))


if __name__=='__main__':main()
