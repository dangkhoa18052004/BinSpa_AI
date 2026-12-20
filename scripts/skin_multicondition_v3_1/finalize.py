"""T08-T12: reference checks, aggregate held-group metrics, bootstrap and handoff."""
import numpy as np
from collections import Counter
from .common import *
from .cache import Cache,filtered,metric_counts
from scripts.skin_multicondition_v1.recall_recovery import operating,capped
from scripts.skin_multicondition_v1.error_analysis import classify_errors
from scripts.skin_multicondition_v1.evaluation.evaluator import coco_metrics,validate_predictions

def gate(m,b,ap,bap,new_weights=False):
    out={};eps=1e-12
    def low(name,value,target):out[name]=None if value is None or target is None else bool(value+eps>=target)
    low('recall_gain',m['recall'],b['recall']+(.01 if new_weights else .02))
    low('small_recall',m['small_recall'],b['small_recall']+(0 if new_weights else .02) if b['small_recall'] is not None else None)
    low('precision',m['precision'],b['precision']+(0 if new_weights else .01))
    out['FP_per_image']=m['FP_per_image']<=b['FP_per_image']*(1 if new_weights else .95)+eps
    for k in range(8):
        if new_weights and k not in PROTECTED:continue
        x,ref=m['per_class'][k],b['per_class'][k];delta=0 if k in [4,7] else .01 if k==6 else .02
        low('recall_'+LABELS[k],x['recall'],ref['recall']-delta if ref['recall'] is not None else None)
        if k in PROTECTED:low('precision_'+LABELS[k],x['precision'],ref['precision']-.02 if ref['precision'] is not None else None)
    if not new_weights:
        low('macro_acne',m['macro_acne_recall'],b['macro_acne_recall']);low('macro_F1',m['macro_F1'],b['macro_F1']);low('AP500_raw',ap,bap)
    return dict(passes=all(v is True for v in out.values()),checks=out,failed=[k for k,v in out.items() if v is not True])

def reference_check(coco,records,cache,thresholds):
    kept=filtered(records,thresholds);p=operating(coco,kept,[0.]*8);gt,fp=classify_errors(coco,kept,[0.]*8);m=cache.metrics(thresholds)
    assert m['TP']==p['counts']['TP'] and m['FP']==p['counts']['FP'] and m['GT']==p['counts']['GT']
    for k,name in enumerate(LABELS):
        for key in ['TP','FP','FN','GT']:assert m['per_class'][k][key]==p['per_class'][name][key]
    for s in SIZES:assert m['per_size'][s]['TP']==sum(g['kind']=='TP' and g['size']==s for g in gt)
    m.update(GT_errors=dict(Counter(g['kind'] for g in gt)),FP_errors=dict(Counter(f['kind'] for f in fp)),completely_missed=sum(g['kind']=='missed' for g in gt))
    return m

def bootstrap(caches,thresholds,folds):
    groups=folds['groups'];ids=[[int(i) for i,g in folds['group_mapping'].items() if g==group] for group in groups]
    gt=np.array([caches['B0'].denominators(i)[0] for i in ids]);sz=np.array([caches['B0'].denominators(i)[1] for i in ids]);ns=np.array([len(i) for i in ids])
    rng=np.random.default_rng(2026);draws=rng.integers(0,8,(2000,8));weights=np.array([np.bincount(ix,minlength=8) for ix in draws]);drawGT=weights@gt;drawSZ=weights@sz;drawN=weights@ns
    names=['recall','small_recall','precision','FP_per_image','nodule_recall','atrophic_scar_recall','hypertrophic_scar_recall']
    out={}
    for scope,vectors in thresholds.items():
        measurements={}
        for config,(name,th) in vectors.items():
            counts=np.array([caches[name].counts(th,i) for i in ids]);sample=(weights@counts.reshape(8,-1)).reshape(2000,8,6)
            tp=sample[:,:,0];fp=sample[:,:,1];total=tp.sum(1);den=total+fp.sum(1)
            divide=lambda a,b:np.divide(a,b,out=np.full(a.shape,np.nan,dtype=float),where=b>0)
            precision=np.divide(total,den,out=np.zeros_like(total,dtype=float),where=den>0)
            measurements[config]=np.stack([divide(total,drawGT.sum(1)),divide(sample[:,:,2].sum(1),drawSZ[:,0]),precision,fp.sum(1)/drawN,*[divide(tp[:,k],drawGT[:,k]) for k in PROTECTED]],axis=1)
        comparisons={}
        for ref,candidate in [('B0_deployed','B0_new'),('B0_deployed','C0_new'),('B0_deployed','A1_new'),('B0_new','C0_new'),('B0_new','A1_new'),('C0_new','A1_new')]:
            delta=measurements[candidate]-measurements[ref];stats={}
            for j,name in enumerate(names):
                a=delta[:,j];a=a[np.isfinite(a)];stats[name]=dict(CI95=np.percentile(a,[2.5,97.5]).tolist() if len(a) else None,valid_replicates=len(a),mean=float(a.mean()) if len(a) else None)
            comparisons[candidate+'_minus_'+ref]=stats
        out[scope]=comparisons
    return dict(at=now(),replicates=2000,seed=2026,groups=groups,unit='inferred source groups, not verified patients',same_group_draws_all_comparisons=True,delta_direction='candidate minus reference; lower FP/image is better',results=out,limitation='Eight inferred groups and nodule32GT; same validation previously used for checkpoints/design/B0 thresholds. Cross-fit addresses threshold sensitivity only, not independent testing or removal of checkpoint selection bias. CI containing0 means uncertain direction, not equivalence.')

def main(deadline):
    assert read_json(REPORT/'search_summary.json')['problems']==27
    assert sha(CONFIG/'protocol.json')==read_json(REPORT/'protocol_lock.json')['protocol_sha256']
    coco,recs,manifest=load_inputs();caches={n:Cache(coco,r) for n,r in recs.items()};folds=read_json(REPORT/'fold_manifest.json');old=manifest['models']['B0']['old_thresholds'];repro=read_json(REPORT/'reproduction.json')['models']
    task(8,'IN_PROGRESS','Recheck selected vectors using standard evaluator; aggregate held predictions before metrics')
    thresholds={scope:{'B0_deployed':('B0',old)} for scope in ['full_val_fit','group_crossfit']};search_results={};supports={}
    for name in ['B0','C0','A1']:
        s=read_json(REPORT/'full_val_search'/f'{name}_full/result.json');search_results[name]=s;thresholds['full_val_fit'][name+'_new']=(name,s['thresholds']);held={};supports[name]=[]
        for f in folds['folds']:
            r=read_json(REPORT/'group_crossfit'/f"{name}_{f['name']}/result.json")
            assert set(r['fit_ids'])==set(f['fit_ids']) and not set(r['fit_ids'])&set(f['held_ids'])
            supports[name].append(dict(fold=f['name'],fit_GT=[x['GT'] for x in r['fit_metrics']['per_class']],held_GT=[x['GT'] for x in r['held_metrics']['per_class']],unsupported_calibration_classes=r['unsupported_calibration_classes'],feasible_fit=r['status']=='FEASIBLE_POINT_FOUND',J=r['J'],thresholds=r['thresholds']))
            for iid in f['held_ids']:assert iid not in held;held[iid]=r['thresholds']
        assert set(held)==set(caches[name].ids);thresholds['group_crossfit'][name+'_new']=(name,held)
    results={};rows=[];classes=[];sizes=[];gates={}
    for scope,configs in thresholds.items():
        results[scope]={};gates[scope]={}
        for name,(model,th) in configs.items():
            assert time.monotonic()<deadline,'INCOMPLETE_BUDGET'
            m=reference_check(coco,recs[model],caches[model],th);m['AP500_raw']=repro[model]['dense']['AP50_95'];m['AP50_raw']=repro[model]['dense']['AP50'];results[scope][name]=m
            rows.append(dict(scope=scope,configuration=name,**{k:m[k] for k in ['TP','FP','FN','GT','recall','small_recall','precision','FP_per_image','macro_acne_recall','macro_F1','AP500_raw','AP50_raw','completely_missed']}))
            for cls in m['per_class']:classes.append(dict(scope=scope,configuration=name,**cls))
            for sz,d in m['per_size'].items():sizes.append(dict(scope=scope,configuration=name,size=sz,**d))
        base=results[scope]['B0_deployed'];bnew=results[scope]['B0_new']
        for name in ['B0_new','C0_new','A1_new']:
            m=results[scope][name];gates[scope][name]=dict(vs_deployed=gate(m,base,m['AP500_raw'],base['AP500_raw']))
            if name!='B0_new':gates[scope][name]['vs_B0_new']=gate(m,bnew,m['AP500_raw'],bnew['AP500_raw'],True)
    # Preserve V3 old thresholds as separate reference rows, never mixed with new fit/cross-fit results.
    for name in ['B0','C0','A1']:
        m=reference_check(coco,recs[name],caches[name],manifest['models'][name]['old_thresholds']);m['AP500_raw']=repro[name]['dense']['AP50_95'];m['AP50_raw']=repro[name]['dense']['AP50']
        rows.append(dict(scope='V3_old_thresholds',configuration=name,**{k:m[k] for k in ['TP','FP','FN','GT','recall','small_recall','precision','FP_per_image','macro_acne_recall','macro_F1','AP500_raw','AP50_raw','completely_missed']}))
    write_csv(REPORT/'comparison.csv',rows,list(rows[0]));write_csv(REPORT/'per_class.csv',classes,list(classes[0]));write_csv(REPORT/'per_size.csv',sizes,list(sizes[0]))
    write_json(REPORT/'aggregate_metrics.json',dict(results=results,thresholds={s:{k:dict(model=v[0],thresholds=v[1]) for k,v in x.items()} for s,x in thresholds.items()}));write_json(REPORT/'gate_results.json',dict(gates=gates,calibration_support=supports,reference='B0 deployed thresholds; both full-val and merged held-group metrics on40images4491GT',raw_AP_unchanged_by_threshold=True))
    # Newly recovered/lost GT relative to B0 deployed; FP additions relative to same model's V3 operating point.
    changes=[];fpchanges=[];b0hits=caches['B0'].matched_ids(old)
    for scope,configs in thresholds.items():
        for name,(model,th) in configs.items():
            if name=='B0_deployed':continue
            hits=caches[model].matched_ids(th)
            for aid in sorted(hits^b0hits):
                g=caches[model].ann[aid];changes.append(dict(scope=scope,configuration=name,change='recovered_vs_B0' if aid in hits else 'lost_vs_B0',image_id=g['image_id'],GT_id=aid,label=LABELS[g['cls']],size=g['size'],box=json.dumps(g['box'])))
            oldth=manifest['models'][model]['old_thresholds']
            for e in caches[model].events:
                if e['TP']:continue
                newt=(th[e['image_id']] if isinstance(th,dict) else th)[e['cls']];was=e['score']>=oldth[e['cls']];isnow=e['score']>=newt
                if was!=isnow:fpchanges.append(dict(scope=scope,configuration=name,change='added_FP_vs_own_V3_threshold' if isnow else 'removed_FP_vs_own_V3_threshold',image_id=e['image_id'],label=LABELS[e['cls']],prediction_index=e['prediction_index'],score=e['score']))
    write_csv(REPORT/'TP_changes.csv',changes,['scope','configuration','change','image_id','GT_id','label','size','box']);write_csv(REPORT/'FP_changes.csv',fpchanges,['scope','configuration','change','image_id','label','prediction_index','score'])
    task(8,'DONE','comparison.csv; per_class.csv; per_size.csv; gate_results.json; TP_changes.csv; FP_changes.csv; all selected vectors match standard evaluator')
    task(9,'IN_PROGRESS','2000 paired resamples of8 inferred groups and fold threshold variability')
    boot=bootstrap(caches,thresholds,folds);write_json(REPORT/'paired_bootstrap.json',boot)
    variation=[]
    for name,fs in supports.items():
        values=np.array([f['thresholds'] for f in fs])
        for k,label in enumerate(LABELS):variation.append(dict(model=name,label=label,full_threshold=search_results[name]['thresholds'][k],fold_min=float(values[:,k].min()),fold_max=float(values[:,k].max()),fold_std=float(values[:,k].std(ddof=1)),unsupported_fit_folds=sum(k in f['unsupported_calibration_classes'] for f in fs)))
    write_csv(REPORT/'threshold_stability.csv',variation,list(variation[0]))
    (REPORT/'stability.md').write_text('# V3.1 threshold sensitivity\n\nEight fixed inferred source groups, not eight verified patients. Twenty-four calibration fits exclude the held group from score grid, max-F1 initialization, reference constraints and objective. Merged results sum TP/FP/GT across all40 held images; percentages are not averaged across folds.\n\nAll held-group predictions still use checkpoints selected on the full historical validation set. This is sensitivity analysis only. B0 deployed reference thresholds also used that validation. No independent test or OOF model-training claim.\n\nPer-fold support/feasibility: gate_results.json; threshold ranges: threshold_stability.csv; paired2000 group bootstrap: paired_bootstrap.json. Protected nodule has32GT, atrophic_scar1233, hypertrophic_scar130. Zero-GT held-fold class recall is None, not0 or1; unsupported calibration classes would be fixed at0.25.\n',encoding='utf8')
    task(9,'DONE','paired_bootstrap.json; stability.md; threshold_stability.csv; per-fold class support;32 noduleGT and8 inferred groups disclosed')
    # Freeze at most one candidate by predeclared gates; no extra search after results.
    eligible=[];full_pass=[]
    for name in ['B0_new','C0_new','A1_new']:
        model=name.split('_')[0];supported=not any(k in PROTECTED for f in supports[model] for k in f['unsupported_calibration_classes'])
        f=gates['full_val_fit'][name];x=gates['group_crossfit'][name]
        if f['vs_deployed']['passes']:full_pass.append(name)
        if f['vs_deployed']['passes'] and x['vs_deployed']['passes'] and supported:
            if name=='B0_new' or (f['vs_B0_new']['passes'] and x['vs_B0_new']['passes']):eligible.append(name)
    newweights=[n for n in eligible if n!='B0_new'];chosen=None
    if newweights:
        def rank(name):
            model=name.split('_')[0];s=search_results[model];m=s['fit_metrics']
            return (s['J'],m['macro_recall'],m['small_recall'],-m['FP_per_image'],*[-t for t in s['thresholds']],-['C0','A1'].index(model))
        chosen=max(newweights,key=rank)
    elif 'B0_new' in eligible:chosen='B0_new'
    outcome='PROMISING_ON_DEVELOPMENT_DATA' if chosen else 'CALIBRATION_UNSTABLE_OR_UNSUPPORTED' if full_pass else 'NO_FEASIBLE_POINT_IN_SEARCH'
    selection=dict(at=now(),status=outcome,chosen_configuration=chosen,full_val_gate_pass=full_pass,eligible_after_crossfit_and_B0new=eligible,active_serving_changed=False,keep_current_B0_serving=True,protocol_sha256=sha(CONFIG/'protocol.json'),gate_results_sha256=sha(REPORT/'gate_results.json'),comparison_sha256=sha(REPORT/'comparison.csv'),bootstrap_sha256=sha(REPORT/'paired_bootstrap.json'),no_training=True,no_independent_test=True,search_only_not_global_impossibility=True)
    if chosen:
        model=chosen.split('_')[0];th=search_results[model]['thresholds'];selection['research_config']=str(CONFIG/'research_candidate.json')
        write_json(CONFIG/'research_candidate.json',dict(status='RESEARCH_ONLY_NOT_DEPLOYED',model=model,weights=manifest['models'][model]['weights'],weights_sha256=manifest['models'][model]['weights_sha256'],thresholds=th,labels=LABELS,profile=manifest['models'][model]['profile'],output_cap=500,score_floor=.001,thresholds_sha256=digest(th),live_API_GPU_verified=False))
    write_json(REPORT/'selection.json',selection);task(10,'DONE','selection.json; at most1 research config if every frozen gate passed; active serving unchanged')
    postprocess(coco,recs,caches,thresholds,manifest,repro,selection)
    report(results,gates,search_results,supports,selection,changes,fpchanges)

def postprocess(coco,recs,caches,thresholds,manifest,repro,selection):
    task(11,'IN_PROGRESS','Cache postprocess/count/round-trip parity; no live API or GPU use')
    checks={};raw_AP={}
    for scope,configs in thresholds.items():
        for name,(model,th) in configs.items():
            payload=dict(labels=LABELS,thresholds=th,cap=500,threshold_rule='>=');encoded=json.dumps(payload,allow_nan=False);decoded=json.loads(encoded)
            assert decoded['labels']==LABELS
            roundtrip={int(k):v for k,v in decoded['thresholds'].items()} if isinstance(th,dict) else decoded['thresholds']
            assert caches[model].metrics(th)==caches[model].metrics(roundtrip)
            kept=filtered(recs[model],roundtrip);counts=sum(len(r['predictions']) for r in kept);m=caches[model].metrics(th)
            assert counts==m['TP']+m['FP'];checks[scope+'_'+name]=dict(status='PASS',retained_predictions=counts,threshold_order_roundtrip=True,reference_TP=m['TP'],reference_FP=m['FP'])
    for name,records in recs.items():
        ap=coco_metrics(coco,validate_predictions(coco,records,500),500)
        assert abs(ap['AP50_95']-repro[name]['dense']['AP50_95'])<1e-12 and digest(records)==manifest['models'][name]['capped_view_sha256']
        raw_AP[name]=dict(before=repro[name]['dense']['AP50_95'],after=ap['AP50_95'],same_raw_prediction_view=True)
    def status(raw_count,kept_count):return 'processed' if kept_count else 'uncertain' if raw_count else 'no_detection'
    assert status(0,0)=='no_detection' and status(2,0)=='uncertain' and status(2,1)=='processed'
    write_json(REPORT/'postprocess_parity.json',dict(at=now(),status='PASS',checks=checks,raw_AP_invariant=raw_AP,response_contract=dict(no_raw_proposals='no_detection; does not mean healthy',raw_but_none_above_threshold='uncertain',retained='processed',technical_decode_errors='separate; not exercised in cache test'),live_API_tested=False,GPU_tested=False,quality_gate_added=False,selection_sha256=sha(REPORT/'selection.json')))
    (REPORT/'RUNTIME_CHECKLIST.md').write_text('# Pending live runtime confirmation\n\nV3.1 tested cached prediction postprocessing only. No live API, GPU inference, image decoding or camera hardware was exercised in this round.\n\nBefore any later adoption: verify exact candidate weights/profile/threshold hashes; compare live raw proposals and cap-before-threshold order; real-image API parity; decode/EXIF/technical errors; closeup and hard-image acceptance; no_detection versus uncertain; latency/VRAM; a separately authorized independent evaluation. No serving change is authorized by this analysis.\n',encoding='utf8')
    task(11,'DONE','postprocess_parity.json; RUNTIME_CHECKLIST.md; cache-only parity and raw AP invariant; no live API/GPU claim')

def report(results,gates,search_results,supports,selection,changes,fpchanges):
    protected=protected_check();total=read_json(REPORT/'search_summary.json');elapsed=spent();sources=read_json(REPORT/'input_manifest.json')
    lines=['# Skin multicondition V3.1 — báo cáo kết quả','',f"Kết luận: **{selection['status']}**. Cấu hình nghiên cứu được giữ: **{selection['chosen_configuration'] or 'không có'}**. B0 đang bàn giao và active serving giữ nguyên. Kết luận V3 vẫn NOT_IMPROVED, không sửa báo cáo hoặc gate cũ.",'',
        'Chỉ CPU: đọc prediction B0/C0/A1 đã lưu, cùng40 ảnh/4.491 GT/tám lớp. Full1280 +tile1920, one-to-one, floor0,001, cap nội bộ2.000/output500. Sort/cap500 trước lọc ngưỡng; không đổi score, box, class, NMS hoặc dữ liệu.','',
        f"Đã chạy đủ27 bài:3 model ×(full-val +8 lượt giữ nhóm), tổng{total['evaluations']:,} phép chấm vector; từng bài≤21.000,6 khởi tạo,≤6 vòng,≤70 ngưỡng/lớp. Đây là coordinate search có giới hạn, không phải nghiệm tối ưu toàn cục.",'']
    for scope,title in [('full_val_fit','Fit trên toàn40 ảnh val'),('group_crossfit','Ghép40 ảnh từ8 nhóm được giữ ngoài phần fit ngưỡng')]:
        lines += ['## '+title,'','| Cấu hình | TP/FP | Recall | Small recall | Precision | FP/ảnh | Nodule TP/32 | Sẹo lõm TP/1233 | Sẹo phì đại TP/130 | AP500 raw |','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for name,m in results[scope].items():lines.append(f"| {name} | {m['TP']}/{m['FP']} | {100*m['recall']:.3f}% | {100*m['small_recall']:.3f}% | {100*m['precision']:.3f}% | {m['FP_per_image']:.3f} | {m['per_class'][4]['TP']} | {m['per_class'][6]['TP']} | {m['per_class'][7]['TP']} | {m['AP500_raw']:.5f} |")
        lines += ['']
        for name,g in gates[scope].items():lines.append(f"- {name}, gate so B0 bàn giao chưa đạt: {', '.join(g['vs_deployed']['failed']) or 'không có'}."+(f" Gate đổi weights so B0-new chưa đạt: {', '.join(g['vs_B0_new']['failed']) or 'không có'}." if 'vs_B0_new' in g else ''))
        lines += ['']
    lines += ['## Diễn giải giới hạn tìm kiếm','', 'Điểm khả thi ban đầu chỉ yêu cầu không giảm các chỉ số/bảo vệ lớp theo protocol; chưa tương đương gate cải thiện. J≥1 mới đáp ứng bốn mục tiêu tăng recall/small/precision và giảmFP, đồng thời vẫn phải qua các gate còn lại. Nếu không tìm thấy điểm đạt thì chỉ kết luận trong grid/khởi tạo/ngân sách đã thử; không chứng minh ngưỡng tốt hơn không tồn tại.','']
    for name,s in search_results.items():lines.append(f"- {name}: {s['status']}; J={s['J']:.6f}; tổng vi phạm chuẩn hóa={s['normalized_violation']:.6f}; vi phạm khác0={ {k:v for k,v in s['violations'].items() if v>0} }.")
    lines += ['', 'Các giá trị C0/A1 trả về khi chưa khả thi là điểm ít vi phạm nhất tìm được, chỉ để báo đánh đổi; không phải candidate được chấp nhận. B0-new cũng được quyền thắng nhưng phải đạt gate mới.', '',
        '## Lỗi, độ nhạy và bất định','', 'Nodule có32 GT, sẹo lõm1.233, sẹo phì đại130. Lost/recovered từng GT cũ: lost_recovered.csv; thay đổi TP của ngưỡng mới so B0: TP_changes.csv; FP thêm/bớt so chính model ở ngưỡng V3: FP_changes.csv. Phân loại FP background chỉ nghĩa không ghép annotation, không xác nhận da sạch.', '',
        'Phân rã lớp/kích thước đầy đủ: per_class.csv, per_size.csv. Bảng comparison.csv có riêng các dòng V3_old_thresholds để đối chiếu. Ngưỡng thay đổi không làm AP raw tăng: đã tính lại và xác nhận bất biến cho mỗi model.', '',
        'Bootstrap ghép cặp2.000 lần seed2026 theo8 nhóm suy đoán, không phải8 bệnh nhân đã xác minh. CI95% cho recall,small,precision,FP/ảnh và ba lớp bảo vệ: paired_bootstrap.json. CI chứa0 thể hiện chưa chắc chiều thay đổi, không chứng minh tương đương. Không bootstrap từng nốt như mẫu độc lập.', '',
        'Cross-fit chỉ giữ nhóm ngoài việc fit ngưỡng. Checkpoint, thiết kế vòng trước và ngưỡng B0 đã dùng toànval; kiểm tra này không xóa selection bias, không tạo test độc lập hoặc OOF training. Nhóm thiếu GT được ghi None cho recall; không gán0/1. Mọi calibration fold được báo support trong gate_results.json và độ dao động ngưỡng trong threshold_stability.csv.', '',
        '## Chi phí và bàn giao','',f"Thời gian phân tích/search đã ghi đến lúc lập báo cáo: {elapsed:.1f} giây (trần14.400giây; không tính thời gian viết code). Artifact mới {storage()['new_GiB']:.4f}GiB (trần2GiB). Đã xác minh cuối{protected} artifact nguồn được bảo vệ.", '',
        'Không train, tải thêm dataset, thêm classifier/ensemble, đổi NMS/cap hoặc active serving. Cache-vs-reference, biên/equality score, duplicate/empty, cap-before-threshold,≥20 vector/model, group separation, thứ tự ngưỡng round-trip và AP raw đều đã kiểm tra. Chưa chạy live API/GPU/camera trong V3.1; xem RUNTIME_CHECKLIST.md.', '',
        'Protocol/grid/input hashes: configs/skin_multicondition_v3_1/protocol.json, protocol_lock.json, input_manifest.json. Tất cả27 vector search giữ trace trong evaluated_vectors.npz; search_log.jsonl ghi số phép chấm/khởi tạo/vòng/lớp. Pareto.csv là frontier quan sát từ những vector khả thi đã thử, không phải frontier toàn cục.', '',
        'Kế hoạch sau vòng này: NEXT_STEPS.md. Cách tái kiểm tra: RUNBOOK.md. Không mở thêm tìm kiếm hoặc training để cứu điểm.']
    (REPORT/'FINAL_REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    next_text='''# Sau V3.1

Đã hoàn thành phân tích CPU và27 bài tìm ngưỡng đã khóa. Không mở thêm grid/seed/khởi tạo, không tự train tiếp. Xem selection.json để biết trạng thái chính xác và gate_results.json để biết các ràng buộc chưa đạt.

Nếu không có cấu hình đủ điều kiện, giữ B0. Chỉ hạ ngưỡng không thể sửa một box sai loại hoặc sai vị trí; box đúng lớp dưới ngưỡng có thể được phục hồi nhưng cần trả giá FP/precision. V3.1 đã đo đánh đổi này dưới ràng buộc bảo vệ lớp thay vì bỏ lớp khó.

Vòng tiếp theo cần một giao thức riêng dựa trên error_diagnosis.md, lost_recovered.csv và FP_changes.csv: phân biệt vấn đề ranking/threshold với thiếu proposal đúng lớp và lỗi định vị; đối chiếu các recipe V1-V3 đã chạy trước khi chọn một thay đổi detector. Không mặc định train thêm YOLO26m, classifier, ensemble hoặc MEMI để giải quyết mọi lỗi.

Nodule32GT và chỉ8 nhóm suy đoán tạo bất định đáng kể. Nếu thiết kế đánh giá OOF trong tương lai, tách nhóm trước train và kiểm tra nguồn gốc checkpoint; không warm-start B0 đã thấy fold rồi gọi là độc lập. V3.1 không yêu cầu người dùng tải/gán nhãn thêm để đóng vòng này.

Trước bất kỳ thay đổi serving nào phải có xác nhận runtime/live API và đánh giá riêng; checklist đã lưu. Vòng này không thay serving và không tuyên bố kiểm định selfie độc lập.
'''
    (REPORT/'NEXT_STEPS.md').write_text(next_text,encoding='utf8')
    (REPORT/'RUNBOOK.md').write_text('''# V3.1 runbook

CPU-only, from E:\\Project\\BinSpa_AI. Status/result: task_board.csv, selection.json, FINAL_REPORT.md. V1/V2/V3 artifacts and active serving are read-only.

Commands actually executed in this round:

```powershell
.\\venv\\Scripts\\python.exe -m scripts.skin_multicondition_v3_1.prepare prepare
.\\venv\\Scripts\\python.exe -m scripts.skin_multicondition_v3_1.prepare lock
.\\venv\\Scripts\\python.exe -m scripts.skin_multicondition_v3_1.verify_cache
.\\venv\\Scripts\\python.exe -m scripts.skin_multicondition_v3_1.search
.\\venv\\Scripts\\python.exe -m scripts.skin_multicondition_v3_1.finalize
```

Do not re-run prepare/lock on completed artifacts. The protocol lock intentionally refuses overwrite. Search resumes completed27 problem outputs by verified protocol/grid hashes; it does not add searches. A running process must finish before invoking another phase. Four-hour cumulative analysis cap and2GiB artifact budget in common.py; interrupted unclosed sessions are accounted conservatively. No GPU/training queue is used.

Inputs come from input_manifest.json; source hashes checked before and after. Predictions are sorted/capped500 before threshold filtering. Canonical class order is in protocol.json. Class curves and every evaluated index vector allow audit without loading model inference. Held-group calibration grids use only fit scores/labels. Fixed B0 deployed reference and checkpoint selection bias are disclosed.

The unchanged original evaluator is reused as pure functions. No V3 entrypoint was called. Scikit-learn threshold documentation was read for the score/decision distinction; its binary estimator is not substituted for detector matching: https://scikit-learn.org/stable/modules/classification_threshold.html

No live API/GPU checks occurred. See RUNTIME_CHECKLIST.md for remaining confirmation before any future adoption. No research config should be treated as approved serving policy.
''',encoding='utf8')
    task(12,'DONE','FINAL_REPORT.md; NEXT_STEPS.md; RUNBOOK.md; all27 searches reported, protected source hashes rechecked; no automatic training')
    write_json(REPORT/'handoff.json',dict(at=now(),status=selection['status'],tasks_complete=13,search_problems=27,vector_evaluations=total['evaluations'],protected_artifacts=protected,source_hashes_pass=True,active_serving_changed=False,live_API_verified=False,GPU_used=False,trained=False,analysis_seconds_so_far=spent(),storage=storage(),selected_research_configuration=selection['chosen_configuration'],selection_sha256=sha(REPORT/'selection.json'),report_sha256=sha(REPORT/'FINAL_REPORT.md')))
    print('V3.1 COMPLETE',selection['status'],'chosen',selection['chosen_configuration'],flush=True)

if __name__=='__main__':
    with session('finalize') as deadline:main(deadline)
