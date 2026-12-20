"""Final evidence pack for the locked technical stop; unknown results stay blank.

This report does not promote technical checkpoints or fabricate seed43/44 metrics.
"""
import csv
from collections import Counter
from .common import *

def csvwrite(name,rows):write_csv(RF/name,rows,list(rows[0]))

def textwrite(name,value):(RF/name).write_text(value.strip()+'\n',encoding='utf8')

def main():
    t=time.perf_counter();ct=time.process_time()
    assert not (RF/'decision.json').exists()
    diag=read_json(RF/'resume_diagnostic.json');assert diag['status']=='FAIL_EXISTING_NUMERICAL_CONTRACT'
    assert diag['serialization_restore_exact'] and diag['inputs_equal'] and diag['RNG_counters_sampler_exact']
    assert not any((UF/f'seed{s}/train/final_EMA.pt').exists() for s in [43,44])
    old=read_json(OLD/'metrics.json');ot=read_json(OLD/'thresholds_by_fold.json');od=read_json(OLD/'decision.json')
    assert od['status']=='INFERENCE_GAIN_BUT_SYSTEM_TRADEOFF'
    metrics=old['metrics']['C3']['S1T1'];aps=old['AP']['C3']['S1']
    bm={'C2_historical':old['historical']['C2_historical'],'C2_S1T1':old['metrics']['C2']['S1T1']}
    ba={'C2_historical':old['historical']['AP_C2_historical'],'C2_S1T1':old['AP']['C2']['S1']}
    resource=read_json(RF/'resource_check.json')
    # Preserve conservative initial CPU-core-time adjudication verbatim. The user
    # clarified CPU-only wall, so it is not the canonical resource verdict.
    oldelig=RF/'resource_eligibility.json'
    oldelig.rename(RF/'eligibility_attempt01_raw_failure.json')
    rawelig=read_json(RF/'eligibility_attempt01_raw_failure.json')
    sessions=read_json(RF/'gpu_sessions.json')
    measured_gpu=sum(x['seconds'] for x in sessions)
    spans=sum(max(0,p.stat().st_mtime-p.stat().st_ctime)+2 for p in UF.glob('*console.log'))
    # Windows st_ctime is creation time. Charge the larger complete console span
    # or in-script time so imports/process startup cannot evade GPU phase budget.
    charged_gpu=max(measured_gpu,spans)
    projected=resource['median_window_seconds']*11400*1.15+1800+charged_gpu
    canonical=dict(at=now(),status='RESOURCE_MEASUREMENT_PASS' if projected<=43200 else 'RESOURCE_NOT_READY',
        projected_total_gpu_seconds=projected,projected_CPU_only_wall_seconds=900,
        budget=LIMITS,CPU_convention='user confirmed:3h CPU-only steps; GPU phase includes train host CPU; host process CPU-seconds reported separately',
        raw_measurement_sha256=sha(RF/'resource_check.json'),raw_eligibility_attempt_sha256=sha(RF/'eligibility_attempt01_raw_failure.json'),
        projected_host_process_CPU_seconds_in_GPU_phases=resource['projected_total_CPU_seconds'],
        measured_GPU_in_script_seconds=measured_gpu,charged_GPU_phase_wall_seconds=charged_gpu,
        ready_for_main=False,technical_QA='FAIL_EXISTING_NUMERICAL_CONTRACT',main_started=False,
        correction='raw eligibility finally block retained RESOURCE_NOT_READY during numerical assertion; actual stop is technical, not resource. No new measurement selected or budget increased.')
    write_json(oldelig,canonical)
    previous=RF/'training_checks.json';previous.rename(RF/'training_checks_before_failure_reporting.json')
    checks=dict(at=now(),status='TECHNICAL_FAILURE',main_started=False,new_train_runs=0,
        seed_wiring='PASS',schedule='PASS',unaffected_QA_reused=read_json(RF/'seed_wiring_checks.json')['unaffected_QA_reused'],
        finite_loss_preflight=True,AMP_preflight=dict(calls=50,successful=47,skips=3,EMA_updates=50),
        seed43=dict(resume='FAIL_EXISTING_NUMERICAL_CONTRACT',boundary_optimizer_calls=3,next_call=4,exact_serialization=True,exact_RNG_counters_sampler=True,identical_inputs=True,
            loss_abs_difference=diag['loss_abs_difference'],max_abs_floating_difference=diag['max_abs_difference'],failed_tensors=diag['failed_floating_tensors'],
            finite_live_and_optimizer=True,export_reload='NOT_RUN_AFTER_RESUME_FAILURE'),
        seed44=dict(initialization='PASS',sampling='PASS',RNG_probe='PASS',resume='NOT_RUN_AFTER_TECHNICAL_STOP',export_reload='NOT_RUN'),
        main_training='NOT_STARTED',contract=diag['existing_contract'],contract_changed=False,recipe_backend_changed=False,
        diagnostic_sha256=sha(RF/'resume_diagnostic.json'))
    write_json(previous,checks)
    write_json(RF/'execution_readiness.json',dict(at=now(),status='TECHNICAL_FAILURE',resource_ready=canonical['status']=='RESOURCE_MEASUREMENT_PASS',
        technical_ready=False,execution_lock_created=False,main_allowed=False,new_clean_main_runs=0,scored_new_checkpoints=0))
    keys=['TP','FP','FN','GT','recall','small_recall','precision','FP_per_image','macro_F1']
    rows=[];per=[]
    for s in [2026,43,44]:
        for scope in ['VAL40','VAL38']:
            available=s==2026;m=metrics[scope];ap=aps[scope]
            row=dict(seed=s,scope=scope,status='REUSED_VERIFIED_HISTORICAL' if available else 'NOT_TRAINED_TECHNICAL_STOP',
                **{k:m[k] if available or k=='GT' else None for k in keys},AP50=ap['AP50'] if available else None,AP50_95=ap['AP50_95'] if available else None)
            for b in bm:
                row.update({f'delta_{b}_{k}':m[k]-bm[b][scope][k] if available else None for k in keys})
                row[f'delta_{b}_AP50_95']=ap['AP50_95']-ba[b][scope]['AP50_95'] if available else None
            rows.append(row)
            for k,p in enumerate(m['per_class']):
                pp=dict(seed=s,scope=scope,status=row['status'],class_id=k,label=p['label'],GT=p['GT'],
                    **{name:p[name] if available else None for name in ['TP','FP','FN','recall','precision','F1']},AP50_95=ap['per_class'][p['label']]['AP50_95'] if available else None)
                for b in bm:
                    pp.update({f'delta_{b}_{name}':p[name]-bm[b][scope]['per_class'][k][name] if available else None for name in ['TP','FP','FN','recall','precision']})
                per.append(pp)
    csvwrite('metrics_by_seed.csv',rows);csvwrite('per_class_by_seed.csv',per)
    stability=[];aggregate=[]
    for scope in ['VAL40','VAL38']:
        for k,p in enumerate(metrics[scope]['per_class']):
            for name in ['TP','FP','FN','recall','precision','F1']:
                stability.append(dict(scope=scope,class_id=k,label=p['label'],metric=name,planned_seeds=3,available_seeds=1,
                    mean=None,sample_SD=None,minimum=None,maximum=None,observed_seed2026_value=p[name],status='THREE_SEED_STABILITY_NOT_ESTIMABLE'))
        for name in [*keys,'AP50_95']:
            aggregate.append(dict(scope=scope,metric=name,planned_seeds=3,available_seeds=1,mean=None,sample_SD=None,minimum=None,maximum=None,
                observed_seed2026_value=aps[scope]['AP50_95'] if name=='AP50_95' else metrics[scope][name],status='THREE_SEED_STABILITY_NOT_ESTIMABLE'))
    csvwrite('per_class_stability.csv',stability);csvwrite('aggregate_stability.csv',aggregate)
    gates=[]
    originaltests=od['tests']['S1T1']
    for s in [2026,43,44]:
        for baseline,test in originaltests.items():
            for condition,value in test['conditions'].items():gates.append(dict(seed=s,family='primary_goals_and_guards',baseline=baseline,
                condition=condition,passes=value if s==2026 else None,status='REUSED' if s==2026 else 'NOT_EVALUATED'))
        for baseline,test in old['legacy_gates']['C3']['S1T1'].items():
            for condition,value in test['checks'].items():gates.append(dict(seed=s,family='legacy',baseline=baseline,condition=condition,
                passes=value if s==2026 else None,status='REUSED' if s==2026 else 'NOT_EVALUATED'))
    csvwrite('gate_status_by_seed.csv',gates)
    passcounts=[]
    for baseline,test in originaltests.items():
        for condition,value in test['conditions'].items():passcounts.append(dict(baseline=baseline,condition=condition,
            known_passing_seeds=int(value),evaluated_seeds=1,planned_seeds=3,passing_seeds_of_three=None,status='NOT_ESTIMABLE'))
    csvwrite('condition_pass_counts.csv',passcounts)
    with (OLD/'GT_transitions.csv').open(encoding='utf8',newline='') as f:source_gt=list(csv.DictReader(f))
    gt=[]
    for r in source_gt:
        flag=r['C3_S1T1'].lower()=='true'
        gt.append(dict(annotation_id=int(r['annotation_id']),image_id=int(r['image_id']),group=r['group'],class_id=int(r['class_id']),label=r['label'],size=r['size'],
            VAL38_included=r['VAL38_included'],TP_seed2026=flag,TP_seed43=None,TP_seed44=None,TP_seed_count=None,known_seed_count=1,known_TP_seed_count=int(flag),
            TP_C2_S1T1=r['C2_S1T1'],TP_C2_historical=r['C2_historical'],status='THREE_SEED_COVERAGE_NOT_ESTIMABLE'))
    assert len(gt)==4491 and sum(r['TP_seed2026'] for r in gt)==2022
    csvwrite('GT_seed_stability.csv',gt)
    csvwrite('GT_seed_stability_summary.csv',[dict(scope='VAL40',GT=4491,evaluated_seeds=1,planned_seeds=3,
        TP_at_0_seeds=None,TP_at_1_seed=None,TP_at_2_seeds=None,TP_at_3_seeds=None,status='NOT_ESTIMABLE')])
    feasibility=[]
    for s in [2026,43,44]:
        for fold in ot['folds']:
            r=ot['results']['C3']['S1T1'][fold['name']]
            feasibility.append(dict(seed=s,fold=fold['name'],fit_images=35,held_images=5,status=r['status'] if s==2026 else 'NOT_FIT_TECHNICAL_STOP',
                feasible=r['feasibility']['combined_feasible'] if s==2026 else None,normalized_violation=r['normalized_violation'] if s==2026 else None,
                threshold4=r['thresholds'][4] if s==2026 else None))
    csvwrite('fit_feasibility_by_fold.csv',feasibility)
    # Retain old per-image/group diagnostics solely as historical references.
    with (OLD/'operating_by_image.csv').open(encoding='utf8',newline='') as f:
        image=[dict(seed=2026,scope='VAL40',historical_only=True,**r) for r in csv.DictReader(f) if r['system']=='C3' and r['policy']=='S1T1']
    csvwrite('image_contributions.csv',image)
    with (OLD/'nodule_selector_audit.csv').open(encoding='utf8',newline='') as f:
        nod=[dict(seed=2026,historical_only=True,**r) for r in csv.DictReader(f) if r['system']=='C3' and r['policy']=='S1T1']
    csvwrite('nodule_selector_audit.csv',nod)
    group_rows=[]
    for (group,k),rr in __import__('itertools').groupby(sorted(image,key=lambda r:(r['group'],int(r['class_id']))),key=lambda r:(r['group'],int(r['class_id']))):
        rr=list(rr);group_rows.append(dict(seed=2026,historical_only=True,group=group,class_id=k,label=LABELS[k],
            TP=sum(int(r['TP']) for r in rr),FP=sum(int(r['FP']) for r in rr),GT=sum(int(r['GT']) for r in rr),status='NO_THREE_SEED_CONCENTRATION_INFERENCE'))
    csvwrite('group_contributions.csv',group_rows)
    ns=read_json(ROOT/'reports/nb2_rfdetr_context_v1/continuation_01/training_summary.json')
    csvwrite('run_summary.csv',[
        dict(seed=2026,status='REUSED_COMPLETE_HISTORICAL',new_main_runs=0,completed_epochs=60,inputs=45600,optimizer_calls=ns['calls'],successful_updates=ns['successful_updates'],AMP_skips=ns['AMP_skips'],EMA_updates=ns['EMA_updates'],
            new_round_train_seconds=0,checkpoint_sha256=ns['candidate_sha256'],resume='historical no main resume; reused exact source'),
        *[dict(seed=s,status='PRE_MAIN_NUMERICAL_QA_FAILURE' if s==43 else 'NOT_STARTED_AFTER_TECHNICAL_STOP',new_main_runs=0,completed_epochs=0,inputs=0,optimizer_calls=0,successful_updates=0,AMP_skips=0,EMA_updates=0,
            new_round_train_seconds=0,checkpoint_sha256=None,resume='technical QA only; no clean main checkpoint') for s in [43,44]]])
    decision=dict(at=now(),status='TECHNICAL_FAILURE',reason='seed43 full-state serialization exact but next-step floating continuation fails unchanged NB2 atol1e-6 rtol1e-5; reproduced',
        main_runs_started=0,main_runs_completed=0,new_60epoch_checkpoints=0,new_quality_inference=0,stability_estimable=False,
        aggregate_repeats_across_three=None,papule_seed_stability=None,hypertrophic_seed_stability=None,nodule_seed_stability=None,image_dominance_across_seeds=None,
        seed2026_status_preserved=od['status'],seed2026_reported_metrics_reused=True,seed43_seed44_missing_not_zero=True,
        failed_contract_tensor_count=len(diag['failed_floating_tensors']),QA_boundary_calls=3,QA_next_call=4,max_abs_difference=diag['max_abs_difference'],next_loss_abs_difference=diag['loss_abs_difference'],
        tolerance_changed=False,recipe_backend_changed=False,resource_ready=canonical['status']=='RESOURCE_MEASUREMENT_PASS',
        request_sha256=sha((Path.home()/'.codex'/'attachments'/'f26f2879-ea78-452f-ae6b-1a56e3a863ef'/'Pasted text.txt')),
        protocol_sha256=sha(RF/'protocol_lock.json'),diagnostic_sha256=sha(RF/'resume_diagnostic.json'),no_deployment=True,no_winner_selected=True)
    write_json(RF/'decision.json',decision)
    m=metrics['VAL40'];ap=aps['VAL40'];tiny=m['small_recall']
    textwrite('FINAL_REPORT.md',f'''# c3_s1t1_seed_stability_v1

Kết luận: **TECHNICAL_FAILURE — dừng trước main**. Chưa train hai run60 epoch seed43/44, chưa có checkpoint EMA60 mới và chưa đánh giá độ ổn định ba seed. Không diễn giải technical stop là thất bại về chất lượng mô hình.

## Điểm đạt và điểm chặn

- Seed2026: tái tạo **chính xác toàn bộ tensor khởi tạo** giữa adapter cũ/mới; lịch45600 input và augmentation seed byte-identical với FT2/NB2. Không train lại seed2026.
- Seed43/44: head, RNG probe, lịch parent/view và augmentation seed khác nhau thật; cùng generator, cùng pool1585 view, cùng464 cửa sổ shift. Mỗi lịch60 epoch,760 input/epoch,4 input/parent/epoch,190 parent; tất cả tile an toàn được dùng. Không có DataLoader/worker RNG.
- Đo50 window đúng1280, microbatch2×accum4; median sau5 warm-up **{resource['median_window_seconds']:.6f}s/window**;47 successful updates,3 AMP skips,50 EMA updates. EMA sau mỗi call kể cả AMP skip theo NB2. Đây là technical preflight, không phải một phần main.
- Dự toán toàn vòng hai run cộng dự phòng15%, QA/inference/evaluation và thời gian kỹ thuật: **{projected/3600:.3f}h GPU <12h**. CPU-only dự phòng900s <3h. User xác nhận CPU hỗ trợ train tính trong pha GPU; process CPU core-time ghi riêng.
- Seed43: full-state serialization/restore **exact**, RNG/counters/sampler và input khớp; next loss abs difference **{diag['loss_abs_difference']}**. Tuy nhiên **{len(diag['failed_floating_tensors'])} tensor model/EMA** không đạt `allclose(atol=1e-6,rtol=1e-5)`; max absolute difference **{diag['max_abs_difference']:.12g}**. Kiểm tra chẩn đoán lặp lại tái hiện lỗi. Gradient norm trước clip khác {abs(diag['gradnorm1']-diag['gradnorm2']):.9g}; state/loss hữu hạn. Các tensor trượt là attention key.bias ở encoder layers7/10/11, cả live và EMA. Bằng chứng phù hợp với sai lệch backward số học; chưa chứng minh được kernel cụ thể là nguyên nhân.
- Không nới dung sai hoặc đổi backend/recipe để vượt QA. Export/reload seed43 chưa chạy sau lỗi resume; numerical QA seed44 chưa chạy do điều kiện dừng kỹ thuật. Initialization/schedule QA của44 đã đạt.

## Metric seed2026 được tái sử dụng

VAL40: TP{m['TP']}, FP{m['FP']}, FN{m['FN']}, GT{m['GT']}; recall{m['recall']:.9f}; tiny{tiny:.9f}; precision{m['precision']:.9f}; FP/ảnh{m['FP_per_image']}; AP50–95{ap['AP50_95']:.9f}; macro-F1{m['macro_F1']:.9f}.

Seed2026 giữ **INFERENCE_GAIN_BUT_SYSTEM_TRADEOFF**. Aggregate goals của2026 đạt so cả hai baseline cố định, nhưng papule guard trượt; so C2 S1T1, papule472/899 so490/899, giảm18/899=0.020022246941>0.02; hypertrophic38TP so39TP. Nodule17TP/18FP. So C2 historical papule472TP so493TP, hypertrophic38TP so38TP. Không đổi seed2026 thành PASS.

## Trả lời năm câu hỏi

1. **Cải thiện tổng có lặp lại không?** Chưa xác định: chỉ có metric2026;43/44 chưa train. Không tính mean/SD/min/max cho ba seed từ một seed và không gọi đây là SEED_SENSITIVE hoặc ổn định.
2. **Papule giảm nhất quán hay biến thiên?** Chưa xác định;2026 giảm21TP so C2 historical và18TP so C2 S1T1. Không suy rộng qua seed.
3. **Hypertrophic và giữ nodule có ổn định?** Chưa xác định.2026 có38TP hypertrophic; nodule17TP/18FP, audit selector lịch sử được dẫn lại. Không suy ra bảo toàn qua seed từ weights B0.
4. **Có bị vài ảnh chi phối?** Chưa đủ ba seed để kết luận. `image_contributions.csv` và `group_contributions.csv` chỉ dẫn lại operating counts2026, đánh dấu historical_only; không phải phân tích biến thiên ba seed. GT4491 trên40 ảnh không được nhân ba; nhóm suy diễn không phải bệnh nhân/cohort mới.
5. **Bước tiếp theo?** Giữ nguyên kết luận phát triển cũ và B0 serving. Bằng chứng mới yêu cầu xử lý/chứng nhận sai lệch numerical continuation trước một vòng huấn luyện được ủy quyền tiếp theo. Chưa có bằng chứng seed stability mới để ưu tiên thay dữ liệu, tune threshold, chọn checkpoint hay triển khai; đánh giá độc lập vẫn cần nếu sau này muốn xác nhận tổng quát hóa.

## Protocol và bảo toàn

`protocol_lock.json` khóa thiết kế trước các phép đo chất lượng mới; `execution_readiness.json` không cho phép main vì QA trượt. S1 quota63/437, full NMS.70 không cap2000 trước quota; T1 phương pháp/grid/starts/rounds/ties và hai baseline được khóa trong thiết kế, nhưng **chưa thực thi inference/search mới**. VAL40 primary; VAL38 phụ bỏ155/86 khỏi held không refit, không độc lập. AP chỉ dùng output selector trước operating threshold nếu thực thi.

Giữ nguyên artifact cũ, dữ liệu/nhãn/split/checkpoint gốc và các thay đổi git của người dùng. Không chạy test45, inference mới, threshold fitting mới, deploy, serving/API/demo edits, commit/push, xóa dữ liệu, thêm seed/epoch hoặc đổi recipe.

Một lỗi đường dẫn `self.cf` trong bản nháp engine được bắt trước main và sửa; evidence attempt01 được giữ nguyên. Một kết quả resource thô ban đầu dùng CPU core-time quá bảo thủ; giữ nguyên và phân xử lại theo quy ước CPU-only đã được user xác nhận, không tăng ngân sách. Lỗi cuối cùng là numerical QA, không phải thiếu tài nguyên hoặc token.

## Bằng chứng

`resume_diagnostic.json` chứa1888 tensor khác bitwise nhưng chỉ6 trượt contract; `training_checks.json`, `seed_wiring_checks.json`, `schedule_checks.json`, `resource_check.json`, `resource_eligibility.json`, `gpu_sessions.json`, checkpoint technical boundary và console logs. Các CSV giữ trống metric43/44 và kết quả ba seed chưa biết, không điền0 giả.

GPU phase wall đã dùng được tính bảo thủ **{charged_gpu:.3f}s ({charged_gpu/3600:.4f}h)**; process CPU trong GPU phases **{sum(x.get('CPU_process_seconds',0) for x in sessions):.3f}s**. Không có run60 epoch mới. Dung lượng và kiểm tra hash744 file được ghi trong `evidence_inventory.json`.
''')
    textwrite('NEXT_ACTION.md','''# NEXT_ACTION

Vòng này kết thúc TECHNICAL_FAILURE trước main. Không tự chạy tiếp seed43/44 hoặc mở vòng khác.

Ưu tiên kỹ thuật nếu có yêu cầu tiếp theo: phân tích sai lệch CUDA backward/attention ở key.bias, chứng nhận full-state continuation dưới contract NB2 hiện hành. Việc nghiên cứu contract/backend khác phải được khai báo thành protocol riêng trước chất lượng; không sửa kết quả QA hoặc âm thầm nới dung sai của vòng này.

Giữ seed2026 INFERENCE_GAIN_BUT_SYSTEM_TRADEOFF; không chọn winner, không deploy. Chưa có bằng chứng stability mới để quyết định thay dữ liệu/huấn luyện. Papule/hypertrophic guard cũ vẫn cần được xem xét ở một nghiên cứu phát triển phù hợp; chưa thực hiện tuning hoặc đánh giá độc lập trong vòng này.
''')
    textwrite('MODEL_CARD.md','''# Phụ lục độ ổn định — c3_s1t1_seed_stability_v1

Trạng thái: TECHNICAL_FAILURE trước main. Không có model60 epoch mới và không có candidate đủ điều kiện dùng. Checkpoint trong runs/.../qa chỉ là full-state technical boundary, không phải model được chấm hoặc đề xuất phục vụ.

Model2026 giữ nguyên NB2 EMA60, COCO-init, RF-DETR Small8 lớp,1280, query300; nghiên cứu C3 dùng NB2 cho0/1/2/3/5/6/7 và B0 cho4. Checkpoint2026 SHA2564663ffab4c4a00e63049707071a926d1d929d1a56f2c0996892082a96e8a07c6. Kết luận giữ INFERENCE_GAIN_BUT_SYSTEM_TRADEOFF.

Dữ liệu đánh giá lịch sử: VAL40,4491 lesion,8 nhóm suy diễn; VAL38 chỉ là loại hai ảnh khỏi held, không phải test độc lập. Không có cohort mới; ba seed không tăng cỡ mẫu. Không ensemble hoặc chọn seed tốt nhất.

Giới hạn mới: không thể đánh giá seed stability vì resume QA43 trượt contract và44 dừng trước numerical QA/main. Không có claims lâm sàng hoặc xác nhận độc lập. B0 serving giữ nguyên.
''')
    textwrite('RUNBOOK.md','''# RUNBOOK — technical stop, không tự khởi chạy main

Workspace: thư mục gốc của repository. Interpreter `.cache/skin_multicondition_v1/envs/rfdetr/Scripts/python.exe`.

Đã thực hiện tuần tự: prepare → preflight attempt01 (lỗi đường dẫn, giữ log) → preflight sửa lỗi (50 window) → eligibility/numerical QA43 (trượt) → resume_diagnostic (tái hiện) → report. Mỗi thời điểm tối đa một process GPU của vòng này. Không terminate ứng dụng người dùng, thay hệ thống hoặc nâng package.

`protocol_lock.json` là design lock; `execution_readiness.json` ghi main_allowed=false. Không có execution_lock.json. `train.py`, `infer.py`, `evaluate.py`, `driver.py` là implementation dự thảo chưa chạy/chưa chứng nhận end-to-end; các guard đòi execution lock và training_checks PASS nên không được khởi chạy.

Các lệnh đã chạy:

```powershell
& '.cache/skin_multicondition_v1/envs/rfdetr/Scripts/python.exe' -m scripts.c3_s1t1_seed_stability_v1.prepare
& '.cache/skin_multicondition_v1/envs/rfdetr/Scripts/python.exe' -m scripts.c3_s1t1_seed_stability_v1.preflight
& '.cache/skin_multicondition_v1/envs/rfdetr/Scripts/python.exe' -m scripts.c3_s1t1_seed_stability_v1.eligibility
& '.cache/skin_multicondition_v1/envs/rfdetr/Scripts/python.exe' -m scripts.c3_s1t1_seed_stability_v1.resume_diagnostic
& '.cache/skin_multicondition_v1/envs/rfdetr/Scripts/python.exe' -m scripts.c3_s1t1_seed_stability_v1.report
```

Lệnh prepare/preflight/report có assert để tránh ghi đè evidence; không chạy lại chúng vào cùng thư mục. Nếu tiếp tục sau này, trước hết đọc decision/training_checks và chỉ mở phạm vi được user ủy quyền. Không dùng technical checkpoint làm init main hoặc EMA60. Không đổi numerical contract, tiêu chí chất lượng hay budget của vòng đã kết thúc.

Full-state checkpoint giữ live/EMA/AdamW/scheduler/scaler/RNG/sampler/counters/hash. Phần serialization đã exact, nhưng next-step state43 không đạt allclose contract NB2. Đây là blocker hiện hành, không phải quyền resume train chính.

Ngân sách: GPU phase wall12h gồm CPU hỗ trợ train; CPU-only wall3h; artifact mới6GiB, reserve15GiB. Chưa tiêu hết ngân sách không phải lý do bỏ qua QA. GPU0 main runs,0 new quality inference,0 new threshold fits. Không test45, serving, deploy, commit/push hoặc xóa dữ liệu.
''')
    preserved=protected_check();disk=storage()
    write_json(RF/'report_checks.json',dict(at=now(),status='PASS',protected=preserved,GT_rows=len(gt),known_TP2026=sum(r['TP_seed2026'] for r in gt),
        unknown_metrics_not_imputed=True,no_main_checkpoints=True,design_lock_intact=True,old2026_status_unchanged=True,
        CPU_only_report_wall_seconds=time.perf_counter()-t,CPU_only_report_process_seconds=time.process_time()-ct,
        CPU_only_phase_conservative_upper_bound_seconds=900,charged_GPU_phase_wall_seconds=charged_gpu,storage=disk))
    inventory={p.relative_to(ROOT).as_posix():dict(sha256=sha(p),bytes=p.stat().st_size) for d in (CF,RF,UF,CODE) for p in d.rglob('*') if p.is_file() and p.name!='evidence_inventory.json' and '__pycache__' not in p.parts}
    write_json(RF/'evidence_inventory.json',dict(at=now(),status='TECHNICAL_FAILURE_EVIDENCE_COMPLETE',files=inventory,
        self_excluded=True,pycache_excluded=True,protected=preserved,storage=storage(),
        GPU_phase_wall_seconds=charged_gpu,CPU_only_phase_wall_upper_bound_seconds=900,budget=LIMITS,
        all_requested_artifacts=True,new_main_runs=0,new_quality_evaluations=0,implementation_end_to_end_validated=False))
    print('REPORT_COMPLETE','TECHNICAL_FAILURE',len(inventory),'artifacts',storage(),flush=True)

if __name__=='__main__':main()
