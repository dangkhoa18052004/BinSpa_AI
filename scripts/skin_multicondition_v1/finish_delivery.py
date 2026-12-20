"""P22-P24: package the already evaluated candidate, report limitations, preserve active serving."""
import csv
import json
import shutil

from .common import ROOT, DATA, REPORT, LABELS, now, sha, read_json, write_json, write_csv
from .recall_recovery import RR
from .final_evaluation import verify_bundle


def main():
    b=verify_bundle(); test=read_json(REPORT/'final_evaluation/test_metrics.json'); robust=read_json(REPORT/'robustness/summary.json')
    assert test['bundle_sha256']==sha(RR/'selected_bundle_manifest.json')==robust['bundle_sha256']
    assert read_json(REPORT/'final_evaluation/runtime_parity.json')['status']=='PASS'
    assert read_json(REPORT/'final_evaluation/candidate_api_integration.json')['status']=='PASS'
    assert read_json(REPORT/'candidate_ui_qa.json')['status']=='PASS_WITH_LIMITATIONS'
    verified=read_json(REPORT/'pre_completion_checks.json'); assert verified['status']=='PASS'
    for path,digest in verified['tested_sources'].items(): assert sha(ROOT/path)==digest, f'Tested source changed: {path}'
    protected=read_json(REPORT/'environment.json')['protected_hashes']
    changed=[p for p,d in protected.items() if not (ROOT/p).exists() or sha(ROOT/p)!=d]
    write_json(REPORT/'protected_integrity_final_rr.json',dict(at=now(),files=len(protected),changed=changed))
    assert not changed, 'Protected source/serving differs; inspect attribution rather than overwriting it'
    dest=ROOT/'models/candidates/skin_multicondition_v1_rr1'; dest.mkdir(parents=True,exist_ok=True)
    def copy_verified(src,name):
        dst=dest/name
        if dst.exists(): assert sha(dst)==sha(src), 'Existing candidate artifact differs'
        else: shutil.copy2(src,dst)
        assert sha(dst)==sha(src)
        return str(dst)
    candidate=dict(b,source_frozen_bundle_sha256=sha(RR/'selected_bundle_manifest.json'))
    candidate['weights']=copy_verified(b['weights'],'detector.pt')
    if b['classifier_weights']: candidate['classifier_weights']=copy_verified(b['classifier_weights'],'classifier.pt')
    write_json(dest/'bundle.json',candidate)
    shutil.copy2(RR/'selected_thresholds.json',dest/'thresholds.json')
    m=test['AP500']; deploy=test['deploy']
    lines=['# BinSpa — kết quả skin_multicondition_v1','',
        f"Đã hoàn thành kế hoạch v1.2 ở mức nghiên cứu và bản demo ứng viên. Kết luận nhánh giảm bỏ sót: **{b['quality_outcome']}**.",
        f"Detector được chọn: `{b['detector_run_id']}`. Profile: `{b['profile']}`; cap đầu ra {b['output_cap']}; classifier: `{b['classifier_run_id'] or 'không giữ'}`.",
        '','## Đánh giá test lịch sử đã khóa','',
        f"{test['test_images']} ảnh, {test['test_GT']} box nguồn. AP50–95 cap500: **{m['AP_primary']:.5f}**; AP50: **{m['dense']['AP50']:.5f}**; macro-F1: **{deploy['macro_F1']:.5f}**; FP/ảnh: **{deploy['FP_per_image']:.3f}**.",
        'Ngưỡng lấy từ validation trước test; không chọn lại mô hình hoặc ngưỡng theo điểm test. Test này là split lịch sử của cùng nguồn, không phải cohort selfie độc lập.',
        '', '| Lớp | GT | AP50–95 | Precision | Recall | F1 |','|---|---:|---:|---:|---:|---:|']
    f=lambda x:'N/A' if x is None else f'{x:.4f}'
    for label in LABELS:
        r=deploy['per_class'][label]
        lines.append(f"| {label} | {r['gt']} | {f(r['AP50_95'])} | {f(r['precision'])} | {f(r['recall'])} | {f(r['F1'])} |")
    lines += ['',f"Bootstrap theo group suy đoán: `{test['uncertainty']}`.",
        '', '## Các nhánh đã thực hiện','',
        '- Benchmark gốc: năm detector, hai recipe; hai finalist có thêm seed 43/44. Giữ toàn bộ lịch sử và checkpoint.',
        '- P19: tám lượt classifier seed42; không ứng viên nào đạt +0,01 macro-F1 trên pipeline cũ. Không chạy bốn lượt classifier finalist.',
        '- RR: audit cap, toàn ảnh 1600/2048 và hai cấu hình tiling. Inference đơn thuần không đạt rule. Fine-tune được kích hoạt bởi tăng coverage nhỏ ở cùng cap.',
        '- Fine-tune: pool train-only, 190 ảnh toàn cảnh + 928 tile hợp lệ; loại 872 ô; lấy mẫu parent trước tile. Pilot có kiểm tra save/resume và reload.',
        '- Quyết định cuối và seed: recall_recovery_v1/FINAL_DECISION.md; gate.json; detector_selection.json; aux_selection.json.',
        '', '## Giới hạn','',
        'Nguồn nhãn chưa được xác minh tính đầy đủ; group không phải ID bệnh nhân đã xác minh. Validation được dùng nhiều lần để phát triển. Các score chưa được hiệu chỉnh thành xác suất.',
        'Các ảnh giảm sáng, blur và JPEG chỉ đo robustness trên ảnh có nhãn; không thay thế kiểm định selfie thật. Ảnh test_img chưa có nhãn chỉ được xem định tính, không có accuracy.',
        'Chưa chứng minh đạt chất lượng lâm sàng hoặc mọi lớp đều đủ dùng. Không suy ra da sạch từ không phát hiện; không suy ra mức độ nặng hay phần trăm diện tích từ box.',
        'Camera thiết bị thật chưa được kiểm thử phần cứng; nhánh camera/upload dùng chung bộ xử lý tệp. Giao diện desktop/khung hẹp và API kỹ thuật đã được kiểm tra.',
        '', '## Bàn giao','',
        'Bản ứng viên ở models/candidates/skin_multicondition_v1_rr1; API/UI riêng ở api/candidates/skin_multicondition_v1. Không thay active serving.',
        'Đọc RUNBOOK.md để chạy cổng 8010. Không cần thuê cloud. Pool ảnh RR đã chuyển sang ổ C và được nối từ đường dẫn E; hash 2.243 tệp đã kiểm tra, bản gốc còn được giữ trên C.',
        f"{len(protected)} tệp được bảo vệ vẫn khớp snapshot ban đầu; không reset/revert thay đổi của người dùng."]
    lines += ['', '## Robustness với cùng ngưỡng đã khóa', '',
              '| Biến đổi validation | AP50–95 | Thay đổi AP | Macro-F1 | Thay đổi F1 |',
              '|---|---:|---:|---:|---:|']
    for name,metrics in robust['variants'].items():
        delta=robust['deltas'][name]
        lines.append(f"| {name} | {metrics['AP_primary']:.5f} | {delta['AP500']:+.5f} | {metrics['macro_F1']:.5f} | {delta['macro_F1']:+.5f} |")
    lines += ['', '## Bảng tổng hợp và bằng chứng tái lập', '',
              '- [So sánh năm detector và seed](detector_val_comparison.md); [các lượt benchmark](detector_runs.csv); [finalist](detector_finalist_runs.csv).',
              '- [So sánh classifier trên pipeline gốc](P19_REPORT.md); [so sánh classifier trên detector mới](recall_recovery_v1/pipeline_ablation.csv).',
              '- [Các lượt fine-tune](recall_recovery_v1/finetune_runs.csv); [trung bình và độ lệch chuẩn seed](recall_recovery_v1/finetune_seed_summary.json).',
              '- [Nguồn dữ liệu](source_register.csv); [giao thức](protocol.md); [phiên bản môi trường](environment-lock.txt).',
              '- Run manifest trong runs/skin_multicondition_v1 ghi recipe, seed, dữ liệu, checkpoint và lịch sử resume. Bundle ghi hash mã nguồn và ngưỡng trước test.',
              f"- Tự kiểm tra kỹ thuật: {verified['unit_tests']} unit tests, browser fixture, runtime_parity.json và candidate_api_integration.json. Đây không phải review độc lập hay xác minh nhãn chuyên môn."]
    (REPORT/'FINAL_REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    card=['# Model card — skin_multicondition_v1_rr1','',
          'Task: eight-class facial per-lesion bounding-box detection, including partial-face crops. Research/demo support, not confirmed diagnosis.',
          f"Detector: {b['detector_run_id']}; classifier: {b['classifier_run_id'] or 'none'}; profile {b['profile']}; output cap {b['output_cap']}.",
          'Data: ACNE-DET author baseline, 190 train / 40 validation / 45 historical test; source ID40 excluded. Mirror is the same cohort, not an independent source.',
          'Training lineage and source/license references: source_register.csv, pretrained_metadata.json, detector manifests and classifier protocol. No new negative/healthy class was invented.',
          f"Historical test AP500={m['AP_primary']:.5f}, AP50={m['dense']['AP50']:.5f}, macro-F1={deploy['macro_F1']:.5f}. Per-class support and uncertainty: FINAL_REPORT.md.",
          'Limitations: single source, inferred groups, annotation completeness unverified, repeated validation development, no verified selfie-domain accuracy. Scores are not calibrated probabilities.',
          'No diagnosis, severity, lesion area percentage, keloid/body-lesion coverage, or universal-image accuracy claim. No detection is not clean skin.',
          'Quality/lighting is not a gate: readable images reach the model. Corrupt/unsupported/resource-limit files and model errors have technical_error responses.',
          'Uploaded images remain in memory; no external image upload and no default image persistence. Camera and upload use the same inference path.']
    (REPORT/'MODEL_CARD.md').write_text('\n\n'.join(card)+'\n',encoding='utf-8')
    runbook='''# Candidate runbook

From the repository root, after all training/evaluation GPU jobs have exited:

```powershell
.\\venv\\Scripts\\python.exe api\\candidates\\skin_multicondition_v1\\server.py --port 8010 --bundle models\\candidates\\skin_multicondition_v1_rr1\\bundle.json
```

Open http://127.0.0.1:8010. GET /health reports the candidate status; POST /analyze accepts multipart field image. Only localhost is bound. The candidate acquires the same lifetime GPU ownership lock as training; one job at a time.

Technical limits: JPEG/PNG/WebP/MPO, 15 MB upload, 40 megapixels. Image orientation is normalized with EXIF. Processed/no_detection/uncertain/technical_error are distinct. Scores are not probabilities. Detailed boxes are optional and use the same predictions as the summary.

Active api/server.py, api/demo.html, serving.json and existing weights were not changed. Rollback is simply stopping port8010; the prior service remains independent. No automatic promotion or deployment occurred.

Check reports/skin_multicondition_v1/task_board.csv and final_handoff.json. For interrupted RR fine-tuning, inspect the manifest and gpu.lock before using train_recovery --resume with the same run ID. Do not start duplicate queues or rerun the test to choose a model.

Disk layout: datasets/skin_multicondition_v1/recall_recovery_v1 is a junction to ~/.cache/binspa_ai_workspace/recall_recovery_v1_20261112. A preserved original copy also exists next to it. Keep the C directory available; storage_migration.json records verification. Original source datasets/checkpoints remain intact.

The camera capture control shares upload handling; physical device camera hardware was not verified. This is a research candidate, not a clinical validation claim.
'''
    (REPORT/'RUNBOOK.md').write_text(runbook,encoding='utf-8')
    board=list(csv.DictReader((REPORT/'task_board.csv').open(encoding='utf-8')))
    for r in board:
        if r['task_id'] in ['P20','P21','P22','P23','P24']:
            r.update(status='DONE',self_check_status='PASS_WITH_DOCUMENTED_LIMITATIONS',updated_at=now(),next_action='Research candidate delivered; active serving unchanged',
                     evidence='Frozen test; runtime parity; API integration; robustness; UI QA; final reports',output_paths='FINAL_REPORT.md; MODEL_CARD.md; RUNBOOK.md; final_handoff.json')
    write_csv(REPORT/'task_board.csv',board,list(board[0]))
    write_json(REPORT/'final_handoff.json',dict(at=now(),status='COMPLETE_RESEARCH_CANDIDATE',quality_outcome=b['quality_outcome'],
        candidate_bundle=str(dest/'bundle.json'),candidate_bundle_sha256=sha(dest/'bundle.json'),test_metrics_sha256=sha(REPORT/'final_evaluation/test_metrics.json'),
        protected_files_unchanged=True,active_serving_changed=False,camera_hardware_verified=False,clinical_quality_established=False,
        reports=['FINAL_REPORT.md','MODEL_CARD.md','RUNBOOK.md','recall_recovery_v1/FINAL_DECISION.md']))
    snapshot=REPORT/'next_experiment_before_delivery_20261112.json'
    if not snapshot.exists(): shutil.copy2(REPORT/'next_experiment.json',snapshot)
    next_plan=read_json(REPORT/'next_experiment.json')
    next_plan.update(at=now(),current_task='P24 COMPLETE_RESEARCH_CANDIDATE',pending_gpu_jobs=0,
                     final_handoff='final_handoff.json',next_action='User may evaluate the separate candidate; no automatic active-serving promotion')
    for experiment in next_plan['experiments']:
        if experiment['id'] in ['classifier_branch','input_resolution_or_tiling']: experiment['status']='COMPLETE'
    write_json(REPORT/'next_experiment.json',next_plan)
    with (REPORT/'decisions.jsonl').open('a',encoding='utf-8') as journal:
        journal.write(json.dumps(dict(id='D039',at=now(),task='P24',decision='Frozen candidate evaluated on historical test, robustness reported without tuning, packaged separately; active serving unchanged.',
                                     evidence='final_handoff.json; FINAL_REPORT.md'),ensure_ascii=False)+'\n')
    print('P24 COMPLETE: research candidate packaged; active serving unchanged',flush=True)


if __name__=='__main__': main()
