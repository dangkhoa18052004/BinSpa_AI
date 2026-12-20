"""V10-V13 freeze, report-only robustness, runtime parity and separate research candidate."""
import io
import shutil
import cv2
import numpy as np
from .common import *
from .runtime import Engine
from scripts.skin_multicondition_v1.recall_recovery import read_bgr
from scripts.skin_multicondition_v1.evaluation.evaluator import evaluate
from scripts.skin_multicondition_v1.recovery_review import bootstrap


def main():
    protected_check();storage_gate();base=read_json(REPORT/'baseline.json')
    finalists=read_json(REPORT/'finalist_lock.json');confirmation=read_json(REPORT/'confirmation.json')
    assert confirmation['status']=='COMPLETE';rid=finalists['selected_run_id']
    quality='NOT_IMPROVED';selected=read_json(REPORT/'profiles/I0/metrics.json');predictions=REPORT/'profiles/I0/predictions.jsonl'
    ci=None;checks=confirmation['checks'];seed_rows=[]
    if rid:
        candidate=read_json(REPORT/'runs'/rid/'metrics.json');ci=bootstrap(base['per_image'],candidate['per_image'])
        stable=len(checks)==2 and all(c['passes'] for c in checks)
        if stable and ci['recall_delta_CI95'][0]>0:
            selected=candidate;predictions=REPORT/'runs'/rid/'predictions.jsonl';quality='IMPROVED'
        else:quality='INCONCLUSIVE'
        for run_id in [rid,*[c['run_id'] for c in checks]]:
            m=read_json(RUNS/run_id/'run_manifest.json');d=read_json(REPORT/'runs'/run_id/'metrics.json')
            seed_rows.append(dict(run_id=run_id,seed=m['seed'],recall=d['point']['micro_recall'] if d['point'] else None,
                macro_F1=d['point']['macro_F1'] if d['point'] else None,AP500=d['AP500']['AP50_95'],keep=d['keep']))
    if seed_rows:write_csv(REPORT/'seed_table.csv',seed_rows,list(seed_rows[0]))
    selection=dict(at=now(),status='COMPLETE',quality_outcome=quality,deploy_seed=42,selected_run_id=rid if quality=='IMPROVED' else read_json(BUNDLE)['detector_run_id'],
        weights=selected['weights'],weights_sha256=selected['weights_sha256'],profile=selected['profile'],thresholds=selected['point']['thresholds'],
        validation_metrics=selected,comparison_to_v1=dict(recall_gain=selected['point']['micro_recall']-base['point']['micro_recall'],
            AP500_gain=selected['AP500']['AP50_95']-base['AP500']['AP50_95'],small_recall_gain=selected['size_recall']['lt8px']-base['size_recall']['lt8px']),
        bootstrap=ci,confirmation=checks,predictions=str(predictions),historical_test_used=False)
    path=REPORT/'selected_bundle_manifest.json'
    if not path.exists():
        write_json(REPORT/'selection.json',selection)
        bundle=dict(at=now(),status='FROZEN_V2_RESEARCH',version='skin_multicondition_v2',quality_outcome=quality,
            detector_run_id=selection['selected_run_id'],weights=selection['weights'],weights_sha256=selection['weights_sha256'],
            profile=selection['profile'],output_cap=500,classifier_run_id=None,thresholds=selection['thresholds'],
            dataset_manifest_sha256=sha(DATA/'manifest.jsonl'),validation_annotations_sha256=sha(DATA/'coco/val.json'),
            protocol_sha256=sha(CONFIG/'protocol.yaml'),selection_sha256=sha(REPORT/'selection.json'),
            code_hashes={str(p.relative_to(ROOT)):sha(p) for p in [*(ROOT/'scripts/skin_multicondition_v2').glob('*.py'),
                         *(ROOT/'api/candidates/skin_multicondition_v2').glob('*.py')]},
            evidence_scope='Validation development research candidate; no new independent test cohort',active_serving_changed=False)
        write_json(path,bundle)
    bundle=read_json(path)
    assert sha(REPORT/'selection.json')==bundle['selection_sha256'] and sha(bundle['weights'])==bundle['weights_sha256']
    for name,digest in bundle['code_hashes'].items():assert sha(ROOT/name)==digest,'Frozen v2 code changed; inspect before resuming'
    task('V10','DONE','selection.json; seed_table.csv; selected_bundle_manifest.json','Frozen runtime parity and report-only robustness')
    out=REPORT/'robustness';out.mkdir(exist_ok=True);coco=read_json(DATA/'coco/val.json')
    expected={r['image_id']:r for r in read_jsonl(predictions)};parity=[];variants={}
    transforms={'brightness_065':lambda x:np.clip(x.astype(float)*.65,0,255).astype(np.uint8),
                'blur_sigma12':lambda x:cv2.GaussianBlur(x,(5,5),1.2),
                'jpeg_q45':lambda x:cv2.imdecode(cv2.imencode('.jpg',x,[cv2.IMWRITE_JPEG_QUALITY,45])[1],cv2.IMREAD_COLOR)}
    with gpu_lock('skin_multicondition_v2_final_runtime_robustness'):
        engine=Engine(path)
        for im in coco['images'][:3]:
            actual=engine.raw_predict(read_bgr(DATA/im['file_name']),im['id'])['predictions'];ref=expected[im['id']]['predictions'];assert len(actual)==len(ref)
            boxdiff=max((float(np.max(np.abs(np.array(a['bbox_xyxy'])-b['bbox_xyxy']))) for a,b in zip(actual,ref)),default=0.)
            scorediff=max((abs(a['detector_score']-b['detector_score']) for a,b in zip(actual,ref)),default=0.)
            assert [p['class_id'] for p in actual]==[p['class_id'] for p in ref] and boxdiff<.001 and scorediff<1e-6
            parity.append(dict(image_id=im['id'],box_max_abs=boxdiff,score_max_abs=scorediff))
        write_json(REPORT/'runtime_parity.json',dict(at=now(),status='PASS',images=parity,bundle_sha256=sha(path)))
        from api.candidates.skin_multicondition_v1.server import create_app
        im=coco['images'][0];app=create_app(engine=engine,bundle_path=path)
        response=app.test_client().post('/analyze',data={'image':(io.BytesIO((DATA/im['file_name']).read_bytes()),'sample.jpg')})
        assert response.status_code==200 and response.json['model_version']=='skin_multicondition_v2'
        assert response.json['image_size']==[im['width'],im['height']]
        write_json(REPORT/'api_integration.json',dict(at=now(),status='PASS',response_status=response.json['status'],predictions=len(response.json['predictions']),bundle_sha256=sha(path)))
        for name,transform in transforms.items():
            cached=out/f'{name}.json'
            if cached.exists():
                detail=read_json(cached);assert detail['bundle_sha256']==sha(path);variants[name]=detail['metrics'];continue
            records=[engine.raw_predict(transform(read_bgr(DATA/im['file_name'])),im['id']) for im in coco['images']]
            jsonl(out/f'{name}.jsonl',records);m=evaluate(coco,records,bundle['thresholds'],500);variants[name]=m
            write_json(cached,dict(at=now(),bundle_sha256=sha(path),metrics=m,predictions_sha256=sha(out/f'{name}.jsonl')))
            print(now(),'V11',name,m['AP_primary'],flush=True)
    old_robust=read_json(V1/'robustness/summary.json')
    comparisons={name:dict(AP500=m['AP_primary'],macro_F1=m['macro_F1'],
        AP500_delta_clean=m['AP_primary']-selected['AP500']['AP50_95'],macro_F1_delta_clean=m['macro_F1']-selected['point']['macro_F1'],
        AP500_delta_v1_same_transform=m['AP_primary']-old_robust['variants'][name]['AP_primary'],
        macro_F1_delta_v1_same_transform=m['macro_F1']-old_robust['variants'][name]['macro_F1']) for name,m in variants.items()}
    write_json(out/'summary.json',dict(at=now(),status='COMPLETE',bundle_sha256=sha(path),variants=variants,comparison=comparisons,
        baseline_source_sha256=sha(V1/'robustness/summary.json'),thresholds_frozen=True,used_for_tuning=False,
        note='Same 40 validation images transformed; not new independent selfies. Per-class/group metrics in each variant.'))
    task('V11','DONE','runtime_parity.json; robustness/summary.json; api_integration.json','Describe available evidence without historical-test reuse')
    evidence=dict(at=now(),status='COMPLETE_RESEARCH_ONLY',independent_new_test_available=False,historical_test_reused_for_tuning=False,
        historical_test_run_in_v2=False,new_test_accuracy=None,clinical_quality_established=False,expert_label_review_complete=False,
        evidence='Train/validation development; group IDs inferred; no fresh cohort independent of every initial checkpoint',quality_outcome=quality)
    write_json(REPORT/'evidence_status.json',evidence)
    (REPORT/'final_evaluation.md').write_text('# V2 final evidence\n\nNo new independent cohort is available. The45 historical test images were viewed in v1 and are neither re-run nor used to tune v2. No part of v1 training data is renamed a fresh test.\n\nReported v2 performance is validation development evidence, with paired inferred-group bootstrap and fixed-policy robustness. No selfie-domain accuracy or clinical efficacy is claimed.\n',encoding='utf-8')
    task('V12','DONE','final_evaluation.md; evidence_status.json','Package separate candidate and limitations')
    protected_check();dest=ROOT/'models/candidates/skin_multicondition_v2';dest.mkdir(parents=True,exist_ok=True)
    weight=dest/'detector.pt'
    if weight.exists():assert sha(weight)==bundle['weights_sha256']
    else:shutil.copy2(bundle['weights'],weight)
    assert sha(weight)==bundle['weights_sha256']
    packaged=dict(bundle,weights=str(weight),source_frozen_bundle_sha256=sha(path));write_json(dest/'bundle.json',packaged)
    write_json(dest/'thresholds.json',dict(thresholds=bundle['thresholds'],source='validation locked before robustness'))
    runs=[]
    for p in sorted(RUNS.glob('*/run_manifest.json')):
        m=read_json(p);runs.append(dict(run_id=m['run_id'],status=m['status'],recipe=m['recipe'],mode=m['mode'],seed=m['seed'],
            epochs=m.get('actual_epochs'),best_epoch=m.get('best_epoch'),AP500=m.get('best_AP500'),peak_reserved_gb=m.get('peak_reserved_gb')))
    write_csv(REPORT/'runs.csv',runs,list(runs[0]))
    points=[('v1 final',base),('v2 delivered',selected)]
    lines=['# BinSpa skin_multicondition_v2 — báo cáo cuối','',f'Kết luận chất lượng: **{quality}**. Đã hoàn tất vòng nghiên cứu; chưa có bộ kiểm định độc lập mới.',
        f"Model bàn giao: `{selection['selected_run_id']}`. Head/profile: `{bundle['profile']}`. Không classifier phụ.",'',
        '| Validation | Micro recall | Precision | Macro-F1 | AP50–95 cap500 | FP/ảnh | Recall <8px |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for name,m in points:
        q=m['point'];lines.append(f"| {name} | {q['micro_recall']:.5f} | {q['precision']:.5f} | {q['macro_F1']:.5f} | {m['AP500']['AP50_95']:.5f} | {q['FP_per_image']:.3f} | {m['size_recall']['lt8px']:.5f} |")
    lines += ['',f"Latency cùng giao thức120 lượt +5 warmup: v1 p95={read_json(REPORT/'profiles/I0/metrics.json')['latency_ms']['p95']:.1f} ms; candidate p95={selected['latency_ms']['p95']:.1f} ms. Chưa có SLA, không gọi realtime.",
        '',f'Bootstrap ghép cặp trên group suy đoán: {ci}. Chọn model/ngưỡng trên val gây selection optimism; group không phải ID bệnh nhân đã xác minh.',
        '', '## Thí nghiệm và nguồn', '',
        '- [Inference I0–I3](inference_comparison.csv), [head audit](head_audit.json), [lượt train](runs.csv), [quyết định chọn](selection.json), [capacity trial](capacity_trial.json).',
        '- [Audit dữ liệu](data_audit.json), [30 ảnh cần review](label_review.csv), [tile bị loại](excluded_tile_analysis.md). Giữ nguyên nhãn nguồn; không xác nhận lại nhãn chuyên môn.',
        '- [Nguồn dữ liệu V1](../skin_multicondition_v1/source_register.csv) và [model card V1](../skin_multicondition_v1/MODEL_CARD.md) giữ nguyên. Dùng lại OOF train đã có cho sampling, không train OOF/classifier mới.',
        '- FT-S và FT-M cùng weights v1 và số mẫu mỗi epoch; khác phân bổ kích thước tile. Nhánh YOLO26m nếu chạy dùng COCO pretraining khác nên không cô lập hiệu ứng dung lượng.',
        '', '## Robustness — chỉ báo cáo, không chọn lại model', '',
        '| Biến đổi | AP500 | Macro-F1 | ΔAP so ảnh gốc | ΔF1 so ảnh gốc |','|---|---:|---:|---:|---:|']
    for name,d in comparisons.items():lines.append(f"| {name} | {d['AP500']:.5f} | {d['macro_F1']:.5f} | {d['AP500_delta_clean']:+.5f} | {d['macro_F1_delta_clean']:+.5f} |")
    lines += ['', '## Giới hạn và bàn giao', '',
        'Mô hình vẫn có thể bỏ sót, nhận nhầm loại và dự đoán trên nền ảnh. Không phát hiện không có nghĩa là da sạch. Score chưa hiệu chỉnh thành xác suất; không chẩn đoán, không đo mức độ nặng hay diện tích từ box.',
        'Không chạy lại test lịch sử để chọn v2. Chưa có selfie được kiểm định độc lập; chưa kiểm tra camera phần cứng. Các kiểm tra tự động là tự kiểm tra kỹ thuật, không phải review độc lập.',
        'Dọn đúng17 cache đã được người dùng đồng ý, thu hồi42,89 GiB; giữ ảnh/nhãn/checkpoint/bundle v1 và active serving. V2 dùng virtual crop, không tạo cache pixel hoặc sao chép pool.',
        'Candidate ở models/candidates/skin_multicondition_v2. Xem [RUNBOOK.md](RUNBOOK.md). Không tự khởi động server hoặc thay active serving.']
    (REPORT/'FINAL_REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    (REPORT/'MODEL_CARD.md').write_text('\n\n'.join(['# V2 research model card',f"Outcome: {quality}; detector {selection['selected_run_id']}; profile {bundle['profile']}; output cap500; no auxiliary model.",
        'Eight original acne/melasma/scar labels. Same190 train /40 validation source cohort, inferred groups, no independently verified label completeness. Existing train OOF predictions used only for weighted sampling.',
        'Validation development results and transformed-validation robustness are not new test or selfie accuracy. The historical45 test images are not reused for v2 tuning. No clinical diagnosis, severity or area estimation.',
        'Readable low-quality/partial images are accepted. Corrupt/unsupported/oversized images and model exceptions are technical errors. No detection does not mean healthy skin. Raw scores are uncalibrated.',
        'Uploaded images stay in memory. Candidate is separate from active serving. Full provenance, limitations, latency and selection results: FINAL_REPORT.md and selection.json.'])+'\n',encoding='utf-8')
    (REPORT/'RUNBOOK.md').write_text('''# V2 candidate runbook

From E:\\Project\\BinSpa_AI after all GPU training/evaluation jobs exit:

```powershell
.\\venv\\Scripts\\python.exe api\\candidates\\skin_multicondition_v2\\server.py --port 8011
```

Open http://127.0.0.1:8011. Uses the existing checked upload/camera UI and response contract, with v2 model/policy metadata. JPEG/PNG/WebP,15 MB,40MP; EXIF corrected; no quality gate. Camera hardware remains unverified. One shared lifetime GPU lock, no external upload, no default image persistence. Stop port8011 to stop the candidate; v1 and active serving are untouched.

Progress: reports/skin_multicondition_v2/task_board.csv, chain_status.json and per-run run_manifest.json. Do not start duplicate queues. On interruption first verify PID/GPU ownership; train --resume uses the same run ID and its full-state weights/last.pt. Protocol and virtual manifest hashes must match. Never rerun completed search to choose a prettier seed.

Reproduction: configs/skin_multicondition_v2/protocol.yaml and inference_protocol.json, virtual_crops.jsonl, original source images/labels, existing OOF hashes and v1 initial weights. Best/last only; no per-epoch checkpoints or pixel cache. V2 does not depend on deleted legacy RGB256 cache files. Do not regenerate those caches inadvertently through old training loaders.

No independent new test cohort exists. Retain the stated research scope; use a fresh properly labeled cohort for any later independent performance claim.
''',encoding='utf-8')
    task('V13','DONE','FINAL_REPORT.md; MODEL_CARD.md; RUNBOOK.md; handoff.json','Research candidate available; user decides adoption')
    write_json(REPORT/'handoff.json',dict(at=now(),status='COMPLETE_RESEARCH_CANDIDATE',quality_outcome=quality,
        candidate_bundle=str(dest/'bundle.json'),candidate_bundle_sha256=sha(dest/'bundle.json'),protected_files_unchanged=True,
        active_serving_changed=False,new_test_accuracy=None,camera_hardware_verified=False,clinical_quality_established=False,
        reports=['FINAL_REPORT.md','MODEL_CARD.md','RUNBOOK.md','selection.json','evidence_status.json']))
    print('V13 COMPLETE research candidate',quality,flush=True)


if __name__=='__main__':main()
