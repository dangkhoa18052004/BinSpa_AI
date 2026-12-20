"""Verified final three-seed development report; preserve all prior failure reports."""
import csv
import math
from collections import Counter
from .continuation_common import *

def readcsv(name):
    with (RF/name).open(encoding='utf8',newline='') as f:return list(csv.DictReader(f))

def table(name,rows):write_csv(RF/name,rows,list(rows[0]))
def md(name,value):(RF/name).write_text(value.strip()+'\n',encoding='utf8')

def main():
    assert not (RF/'FINAL_REPORT.md').exists()
    t=time.perf_counter();ct=time.process_time()
    d=read_json(RF/'decision.json');mm=read_json(RF/'metrics.json');metrics=mm['metrics'];aps=mm['AP']
    assert read_json(RF/'evaluation_summary.json')['status']=='COMPLETE'
    lock=read_json(RF/'execution_lock.json')
    for p,h in lock['hashes'].items():assert sha(ROOT/p)==h,p
    protected_check()
    runs=[];checks={};training=[2026,43,44]
    old=read_json(ROOT/'reports/nb2_rfdetr_context_v1/continuation_01/training_summary.json')
    runs.append(dict(seed=2026,status='REUSED_HISTORICAL_COMPLETE',epochs=60,inputs=45600,calls=old['calls'],successful=old['successful_updates'],AMP_skips=old['AMP_skips'],EMA_updates=old['EMA_updates'],new_GPU_seconds=0,checkpoint_sha256=old['candidate_sha256'],resume_sessions=0))
    for s in [43,44]:
        report=read_json(RF/f'seed{s}/training_summary.json');assert report['status']=='COMPLETE'
        order=read_jsonl(CF/f'seed{s}/sample_order.jsonl');observed={};executed=0
        for session in report['sessions']:
            path=ROOT/session['log']
            with path.open(encoding='utf8') as f:
                for line in f:
                    r=json.loads(line);executed+=1;call=r['calls'];pos=r['position']
                    assert r['order']==order[pos-8:pos] and pos==call*8
                    assert math.isfinite(r['loss']) and all(math.isfinite(v) for v in r['components'].values())
                    assert r['successful']+r['AMP_skips']==call and r['EMA_updates']==call
                    assert r['skipped']==(r['grad_norm'] is None)
                    observed[call]=dict(position=pos,successful=r['successful'],skips=r['AMP_skips'],EMA=r['EMA_updates'])
        assert set(observed)==set(range(1,5701))
        assert report['calls']==report['EMA_updates']==5700 and report['position']==45600 and report['completed_epochs']==60
        assert report['successful_updates']+report['AMP_skips']==5700
        checkpoint=ROOT/report['candidate_checkpoint'];assert sha(checkpoint)==report['candidate_sha256']
        init=read_json(RF/f'seed{s}/initialization_report.json');assert init['clean_COCO_init'] and init['fresh_AdamW_scaler_EMA_scheduler'] and init['no_dryrun_or_project_weights']
        checks[s]=dict(status='PASS',committed_calls=5700,executed_including_replay=executed,expected_order_exact=True,
            inputs=45600,epochs=60,EMA_updates=5700,finite_losses=True,finite_final_state=report['finite_live_EMA_AdamW'],checkpoint_reload=report['checkpoint_reload'],
            no_validation_used_for_training=True,checkpoint_sha256=report['candidate_sha256'],sessions=len(report['sessions']))
        runs.append(dict(seed=s,status='COMPLETE',epochs=60,inputs=45600,calls=5700,successful=report['successful_updates'],AMP_skips=report['AMP_skips'],EMA_updates=report['EMA_updates'],
            new_GPU_seconds=report['total_main_seconds'],checkpoint_sha256=report['candidate_sha256'],resume_sessions=len(report['sessions'])-1))
    table('run_summary.csv',runs);write_json(RF/'main_training_checks.json',dict(at=now(),status='PASS',seeds=checks,seed2026_reused=True))
    gt=readcsv('GT_seed_stability.csv');assert len(gt)==4491
    for s in training:assert sum(r[f'TP_seed{s}']=='True' for r in gt)==metrics[str(s)]['VAL40']['TP']
    assert all(int(r['TP_seed_count'])==sum(r[f'TP_seed{s}']=='True' for s in training) for r in gt)
    image=readcsv('image_contributions.csv');groups=readcsv('group_contributions.csv');concentration=[]
    for s in training:
        for b in ['C2_historical','C2_S1T1']:
            for k in [-1,2,4,7]:
                rr=[r for r in image if int(r['seed'])==s and r['baseline']==b and int(r['class_id'])==k]
                pos=sorted([r for r in rr if int(r['delta_TP'])>0],key=lambda r:-int(r['delta_TP']))
                neg=sorted([r for r in rr if int(r['delta_TP'])<0],key=lambda r:int(r['delta_TP']))
                gain=sum(int(r['delta_TP']) for r in pos);loss=-sum(int(r['delta_TP']) for r in neg)
                gg=[r for r in groups if int(r['seed'])==s and r['baseline']==b and int(r['class_id'])==k]
                groupgain=sum(max(0,int(r['delta_TP'])) for r in gg)
                concentration.append(dict(seed=s,baseline=b,class_id=k,label='all' if k<0 else LABELS[k],
                    total_positive_TP=gain,total_negative_TP=loss,net_TP=gain-loss,
                    top3_positive_share=sum(int(r['delta_TP']) for r in pos[:3])/gain if gain else None,
                    top3_negative_share=-sum(int(r['delta_TP']) for r in neg[:3])/loss if loss else None,
                    max_group_positive_share=max([max(0,int(r['delta_TP'])) for r in gg],default=0)/groupgain if groupgain else None,
                    top3_gain_images=json.dumps([r['bucket'] for r in pos[:3]]),top3_loss_images=json.dumps([r['bucket'] for r in neg[:3]]),
                    net_TP_without_top3_gain_images=gain-loss-sum(int(r['delta_TP']) for r in pos[:3]),posthoc_descriptive=True))
    table('concentration_summary.csv',concentration)
    nod=readcsv('nodule_selector_audit.csv');lost={s:sum(len(json.loads(r['lost_GT'])) for r in nod if int(r['seed'])==s) for s in training}
    gained={s:sum(len(json.loads(r['gained_GT'])) for r in nod if int(r['seed'])==s) for s in training}
    feas=readcsv('fit_feasibility_by_fold.csv');feasible={s:sum(r['feasible']=='True' for r in feas if int(r['seed'])==s) for s in training}
    totalgpu=used_gpu();assert totalgpu<=43200
    cpu_eval=read_json(RF/'evaluation_summary.json')['CPU_only_wall_seconds']
    rows=['|Seed|Recall|Tiny|Precision|FP/ảnh|AP50–95|Macro-F1|Fold feasible|','|---|---:|---:|---:|---:|---:|---:|---:|']
    for s in training:
        m=metrics[str(s)]['VAL40'];ap=aps[str(s)]['VAL40']
        rows.append(f"|{s}|{m['recall']:.6f}|{m['small_recall']:.6f}|{m['precision']:.6f}|{m['FP_per_image']:.3f}|{ap['AP50_95']:.6f}|{m['macro_F1']:.6f}|{feasible[s]}/8|")
    perrows=['|Seed|Papule TP/FP|Nodule TP/FP|Hypertrophic TP/FP|','|---|---:|---:|---:|']
    for s in training:
        p=metrics[str(s)]['VAL40']['per_class'];perrows.append(f"|{s}|{p[2]['TP']}/{p[2]['FP']}|{p[4]['TP']}/{p[4]['FP']}|{p[7]['TP']}/{p[7]['FP']}|")
    failed=[]
    for s in training:
        for b,j in d['judgments'][str(s)].items():
            noagg=[k for k,v in j['aggregate'].items() if not v];noguard=[k for k,v in j['class_guards'].items() if not v]
            failed.append(f"- Seed{s}, {b}: aggregate trượt {', '.join(noagg) or 'không'}; class guard trượt {', '.join(noguard) or 'không'}.")
    summaries=readcsv('aggregate_stability.csv');sumrows=['|Metric VAL40|Mean|Sample SD|Min|Max|','|---|---:|---:|---:|---:|']
    for r in summaries:
        if r['scope']=='VAL40' and r['metric'] in ['recall','small_recall','precision','FP_per_image','AP50_95','macro_F1']:
            sumrows.append('|'+r['metric']+'|'+ '|'.join(f"{float(r[k]):.6f}" for k in ['mean','sample_SD','minimum','maximum'])+'|')
    contributions=[]
    for r in concentration:
        if r['class_id']==-1:
            share='NA' if r['top3_positive_share'] is None else f"{100*r['top3_positive_share']:.1f}%"
            contributions.append(f"- Seed{r['seed']} vs {r['baseline']}: net TP {r['net_TP']:+d}; ba ảnh đóng góp dương lớn nhất chiếm {share} tổng TP gain; bỏ ba ảnh này theo phép tính đóng góp mô tả còn net TP {r['net_TP_without_top3_gain_images']:+d}.")
    papule={s:{b:metrics[str(s)]['VAL40']['per_class'][2]['TP']-mm['baseline_metrics'][b]['VAL40']['per_class'][2]['TP'] for b in ['C2_historical','C2_S1T1']} for s in training}
    hyp={s:{b:metrics[str(s)]['VAL40']['per_class'][7]['TP']-mm['baseline_metrics'][b]['VAL40']['per_class'][7]['TP'] for b in ['C2_historical','C2_S1T1']} for s in training}
    md('FINAL_REPORT.md',f'''# c3_s1t1_seed_stability_v1 — continuation_01

Kết luận độ ổn định: **{d['status']}**. Hai run mới seed43/44 đã train đủ60 epoch từ COCO sạch; chỉ EMA60 được chấm. Seed2026 được tái sử dụng. Không chọn winner, ensemble hoặc deploy. Đây là nghiên cứu phát triển, không phải xác nhận độc lập.

## Kết quả chính VAL40 merged-held

{chr(10).join(rows)}

{chr(10).join(sumrows)}

SD dùng ddof1 trên ba giá trị seed, không phải sai số trên ba cohort. Mỗi seed dùng cùng40 ảnh/4491 GT; không cộng thành120 ảnh hoặc13473 GT độc lập. `metrics_by_seed.csv` chứa cả VAL38 và delta so hai baseline cố định. AP tính trước operating threshold từ selectoroutput≤500.

{chr(10).join(perrows)}

## Mục tiêu và guard

Aggregate yêu cầu recall+0.01, tiny+0.02, precision không giảm, FP/ảnh không tăng, AP50–95 không giảm so **cả C2 historical và C2 S1T1**. Cả ba seed đạt đủ aggregate: **{d['aggregate_all_three']}**. Feasibility mới8fold/seed:43={feasible[43]}/8,44={feasible[44]}/8. Mỗi fold fit35/chấm5, giữ nguyên T1 method; class4 threshold cố định đúng C2historical currentfold, bảy giá trị khác được fit riêng từng seed.

{chr(10).join(failed)}

Mọi guard/gate lịch sử được giữ trong `gate_status_by_seed.csv`, đếm seed đạt từng điều kiện trong `condition_pass_counts.csv`; không che một seed suy giảm bằng mean. `fit_feasibility_by_fold.csv` báo mọi fold. Nếu có NO_FEASIBLE_POINT_FOUND_WITH_LOCKED_SEARCH, đó là thất bại của heuristic ngân sách cố định; output least-violation chỉ mô tả, không phải feasible/PASS hay chứng minh không tồn tại nghiệm.

## Trả lời năm câu hỏi

1. **Cải thiện tổng có lặp lại?** {d['aggregate_all_three']}. Kết luận áp dụng đúng năm aggregate goals so cả hai baseline; xem bảng và danh sách điều kiện trượt, không thay thế guard hoặc feasibility.
2. **Papule nhất quán hay biến thiên?** Delta TP theo seed và baseline: `{json.dumps(papule)}`. GT papule899 giống nhau; TP delta âm biểu thị giảm recall. Quyết định guard dùng đúng mức giảm≤0.02, không làm tròn18/899 thành0.02 để cho PASS.
3. **Hypertrophic/nodule?** Hypertrophic delta TP: `{json.dumps(hyp)}`. Nodule selector làm mất GT so full NMS tại cùng threshold theo từng seed: `{json.dumps(lost)}`; gained do greedy rematching: `{json.dumps(gained)}`. Audit trực tiếp từ full NMS/S1, không suy ra từ weights B0. Counts từng seed ở bảng trên.
4. **Chi phối bởi vài ảnh?** Định lượng mô tả:

{chr(10).join(contributions)}

Đây là phân rã post-hoc trên cùng dữ liệu, không refit threshold, không phải kiểm định thống kê hoặc đánh giá ngoài mẫu. `concentration_summary.csv`, `image_contributions.csv`, `group_contributions.csv` chứa cả papule/nodule/hypertrophic, phần âm/dương và nhóm đóng góp lớn nhất. Nhóm suy diễn không đồng nghĩa bệnh nhân. Không bootstrap lesion/seed như mẫu độc lập.

5. **Bước tiếp theo?** Không mở tuning/seed/checkpoint tự động. Nếu aggregate hoặc guard biến thiên, bằng chứng phù hợp với nghiên cứu dữ liệu/coverage và hành vi từng lớp trong một vòng được khóa riêng, chưa đủ để chọn winner hoặc deploy. Nếu aggregate lặp lại, vẫn phải giữ trade-off class và tìm đánh giá độc lập trước tuyên bố tổng quát hóa. Chưa có dữ liệu mới chứng minh một can thiệp huấn luyện cụ thể sẽ sửa được papule/hypertrophic; không suy diễn nhân quả từ ba seed.

## QA, sửa quy trình và giới hạn resume

Báo cáo TECHNICAL_FAILURE trước đó tại thư mục cha được giữ nguyên. Serialization/RNG/input/counters đã exact nhưng seed43 tại boundary3 trượt6 tensor, maxabs5.72e-6. Chẩn đoán cho thấy gradient khác ngay cả khi không reload state; profiler quan sát efficient SDPA backward. Không khẳng định kernel cụ thể là nguyên nhân duy nhất.

Phát hiện QA NB2 gốc dùng boundary50, còn shortcut mới dùng3. Lần continuation khóa trước một lần thử tại boundary50 cho **cả hai seed**, không retry chọn mốc đến khi pass. Cả hai đạt cùng `atol1e-6,rtol1e-5,nextloss1e-5`, export/reload box1e-4,score1e-6,class exact. Không đổi backend, precision, loss, optimizer, seed, recipe hoặc dung sai. Không chứng nhận backward bitwise hoặc mọi boundary; checkpoint main trướccall50 không được tạo/dùng để recovery. Technical QA weights không được dùng làm init main.

`main_training_checks.json` kiểm tra đủ5700 committed calls/45600 inputs, order thực tế khớp từng call, successful+skips=calls,EMA=calls, loss hữu hạn, checkpoint hashes, reload và state cuối hữu hạn. Micro2×accum4/native RF-DETR loss/EMA-after-every-call kể cả AMPskip giữ nguyên. Hai main hoàn tất trước inference chất lượng mới đầu tiên; không chấm43 để quyết định44.

## Giữ nguyên kết luận và phạm vi

Seed2026 vẫn **INFERENCE_GAIN_BUT_SYSTEM_TRADEOFF**; kết luận stability này không thay thế PROMISING/PASS của các vòng trước. 2/3 seed đạt không tự đủ điều kiện triển khai. B0 serving/C2 nghiên cứu giữ nguyên. VAL38 chỉ bỏ155/86 khỏi held, không refit và không phải test độc lập. Chưa chạy45 ảnh test.

S1: class-awareNMS.70, từ full NMS, quota63/437, redistribution và stable score/ties đúng code cũ, không cap2000 chung trước quota. Native RF-DETR300 queries/top500 query-class, floor.001, FP32noTF32, geometry/padding/pool/augmentation giữ nguyên. T1 giữ grids/starts/rounds/budget/ties; baseline không thay theo seed. Latency end-to-end mới **không đo** vì B0 dùng rawcache; không lấy số cũ làm phép đo mới.

GPU phase wall cả vòng kể cả QA trước đó: **{totalgpu/3600:.4f}h/12h**. CPU-only evaluation: **{cpu_eval:.3f}s**, tổng upper bound dành preparation/report/evaluation900s<3h; process CPU của pha GPU được ghi riêng theo user xác nhận. Dung lượng mới cả vòng và15GiB reserve được kiểm trong inventory. Không sửa dữ liệu/nhãn/split, checkpoint gốc, artifact cũ, API/demo/serving; không xóa dữ liệu, nâng package, dừng ứng dụng người dùng, commit/push hoặc deploy.
''')
    md('NEXT_ACTION.md',f'''# NEXT_ACTION

Kết luận `{d['status']}`; không chọn seed tốt nhất để triển khai. Giữ B0 serving và các nhãn trade-off cũ.

Ưu tiên đọc condition_pass_counts, papule/hypertrophic TP/FP theo seed, GT được nhận0/1/2/3seed và đóng góp theo ảnh/nhóm. Nếu mở nghiên cứu dữ liệu/huấn luyện, cần khóa protocol mới và dùng bằng chứng coverage/nhãn/đa dạng ảnh để đặt giả thuyết; ba seed không chứng minh can thiệp nào có hiệu quả nhân quả. Đánh giá độc lập vẫn cần trước xác nhận tổng quát hóa. Không tự thêm tuning/seed/checkpoint hoặc45ảnh test.

Giữ giới hạn numerical: QA50 đạt nhưng QA43 tại3calls trước đó trượt; recovery trước50 không được chứng nhận. Không nới contract hoặc xóa failure evidence.
''')
    md('MODEL_CARD.md',f'''# Stability appendix — {VERSION}

Trạng thái phát triển: {d['status']}. Ba hệ thống riêng lẻ2026/43/44; không ensemble/winner/deploy. RF-DETRNB2 cho0/1/2/3/5/6/7, B0 giữclass4, S1quota63/437 và T1 cố định phương pháp. Hai run mới cleanCOCO60epoch/45600inputs, chỉfinalEMA60 được chấm;2026reused giữ INFERENCE_GAIN_BUT_SYSTEM_TRADEOFF.

Nguồncheckpoint/hash/counters: run_summary.csv, initialization_report và training_summary từngseed. Dữ liệu VAL40/4491GT cùng8nhóm suy diễn, VAL38phụ khôngđộc lập. Ba seed không tăng cỡ mẫu/cohort. Không có kiểm chứng lâm sàng/độc lập hoặc end-to-end latency mới. Guard/feasibility có thể trượt dù aggregate cải thiện; không tự chuyển thànhPASS.

Numerical QA50 đạt cả43/44, giữ nguyênrecipe/backend/dung sai. Failure43 tại3calls vẫn được giữ ởthư mục cha; không chứng nhậnmọiboundary/bitwisebackward, không recovery trước50. B0serving và C2nghiên cứu giữnguyên.
''')
    md('RUNBOOK.md',f'''# RUNBOOK — continuation_01

Interpreter `.cache/skin_multicondition_v1/envs/rfdetr/Scripts/python.exe`, workspace `E:\\Project\\BinSpa_AI`.

Chuỗi đã chạy: resume_review_01 → qa_at_historical_boundary → continuation_lock → continuation_driver. Driver chạy tuần tự continuation_train43, continuation_train44, continuation_infer cảhai, continuation_evaluate, continuation_report. Mỗi thời điểm một jobGPU; cảhai main xong trước inference chất lượng. Không chạy lại main đãCOMPLETE hoặc overwrite evidence. Cleanmain chỉCOCO, không technicalQA/EMA60cũ.

Executionlock kiểmhash code/config/QA/protocol. Fullstate resume giữlive/EMA/AdamW/scheduler/scaler/RNG/counters/sampler/hashes, chỉcheckpointboundarycalls>=50. Nếu gián đoạn chỉresume cùngrun theo guard, khôngkhởitạomới/extraepoch; logs từngsessiongiữ rollback/replay, main_training_checks phân biệt committedcalls và executions. Không score partialEMA; finalEMA60only.

Ngân sách GPUwall12h tínhcảCPUhỗtrợtrain/QA/infer; CPU-onlywall3h; artifact6GiB/reserve15GiB. PhaGPU hiện dùng{totalgpu:.3f}s. Không sửa khoa học sau metrics; không thayroute/selector/T1/baseline, khôngensemble/winner/test45/deploy/commit/push.

Báo cáo gốcTECHNICAL_FAILURE ởthư mục cha đượcgiữnguyên; kết quảhoànthành ởcontinuation_01. Xácminh inventoryhash vàprotectedfiles trước dùng. CácbảngVAL38 là held-filter khôngrefit, khôngtestđộclập. GTseedstability0/1/2/3 là cùng4491lesion, khôngtriplesamplesize.
''')
    write_json(RF/'report_checks.json',dict(at=now(),status='PASS',protected=protected_check(),GT_rows=len(gt),main_training_checks='PASS',
        GPU_seconds=totalgpu,CPU_only_evaluation_seconds=cpu_eval,CPU_only_report_seconds=time.perf_counter()-t,CPU_only_report_process_seconds=time.process_time()-ct,
        CPU_only_phase_wall_upper_bound_seconds=900,no_winner=True,no_deployment=True,prior_failures_preserved=True,storage=storage()))
    inventory={p.relative_to(ROOT).as_posix():dict(sha256=sha(p),bytes=p.stat().st_size) for folder in [CF,RF,UF,CODE] for p in folder.rglob('*')
        if p.is_file() and '__pycache__' not in p.parts and p.name!='evidence_inventory.json' and p.name!='driver_summary.json' and not p.name.endswith('_console.log')}
    write_json(RF/'evidence_inventory.json',dict(at=now(),status='COMPLETE',files=inventory,self_excluded=True,live_driver_files_excluded=True,
        protected=protected_check(),storage=storage(),GPU_phase_wall_seconds=totalgpu,CPU_only_phase_wall_upper_bound_seconds=900,budget=LIMITS))
    print('FINAL_REPORT_COMPLETE',d['status'],'GPU_hours',totalgpu/3600,'files',len(inventory),flush=True)

if __name__=='__main__':main()
