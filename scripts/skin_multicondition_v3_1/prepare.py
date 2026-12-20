"""T00-T04: verify frozen inputs, reproduce old points, diagnose, then lock search."""
import argparse
from collections import Counter,defaultdict
import numpy as np
from .common import *
from .cache import Cache
from scripts.skin_multicondition_v1.recall_recovery import operating,capped
from scripts.skin_multicondition_v1.evaluation.evaluator import validate_predictions,coco_metrics,fit_thresholds,iou
from scripts.skin_multicondition_v1.error_analysis import classify_errors

def prepare():
    import psutil
    task(0,'IN_PROGRESS','CPU-only V3.1 preflight; closed V3 queue will not be invoked')
    if not (REPORT/'protected_files.json').exists():
        hashes=read_json(V3/'protected_files.json')['hashes'];assert all(sha(p)==h for p,h in hashes.items())
        for base in [V3,ROOT/'scripts/skin_multicondition_v3',ROOT/'configs/skin_multicondition_v3']:
            for p in base.rglob('*'):
                if p.is_file() and '__pycache__' not in p.parts:hashes[str(p.resolve())]=sha(p)
        hashes[str(PLAN)]=sha(PLAN)
        write_json(REPORT/'protected_files.json',dict(at=now(),hashes=hashes))
    jobs=[]
    own={os.getpid()}|{p.pid for p in psutil.Process().parents()}
    for p in psutil.process_iter(['name','cmdline']):
        cmd=p.info['cmdline'] or []
        if p.pid not in own and 'python' in (p.info['name'] or '').lower() and any('skin_multicondition' in x or 'api/' in x or 'api\\' in x for x in cmd):jobs.append(dict(pid=p.pid,command=cmd))
    assert not any(any('train' in x or '.queue' in x for x in p['command']) for p in jobs),'Another research train/queue exists; inspect before proceeding'
    write_json(REPORT/'preflight.json',dict(at=now(),CPU_only=True,CUDA_VISIBLE_DEVICES=os.environ['CUDA_VISIBLE_DEVICES'],jobs=jobs,V3_status=read_json(V3/'queue_state.json'),gpu=command(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader']),storage=storage(),active_serving_changed=False,baseline_reference='V1 RR research bundle kept by V2/V3; active service configuration not modified',plan_sha256=sha(PLAN)))
    task(0,'DONE','preflight.json; protected_files.json; CPU only, no existing queue reopened')
    task(1,'IN_PROGRESS','Checking weights, prediction provenance, profile and annotations')
    b=read_json(V3/'baseline.json');models={'B0':dict(weights=b['weights'],weights_sha256=b['weights_sha256'],predictions=b['predictions'],predictions_sha256=b['predictions_sha256'],old_thresholds=b['deployed']['point']['thresholds'],old_metrics=str(V3/'baseline.json'))}
    for name in ['C0','A1']:
        p=V3/'evaluations'/f'skin_multicondition_v3_{name}_s42_B_full'/'metrics.json';m=read_json(p)
        models[name]={k:m[k] for k in ['weights','weights_sha256','predictions','predictions_sha256']};models[name].update(old_thresholds=m['point']['thresholds'],old_metrics=str(p))
    cfg=read_json(ROOT/'configs/skin_multicondition_v3/protocol.json');lock=read_json(V3/'protocol_lock.json')
    assert sha(ROOT/'configs/skin_multicondition_v3/protocol.json')==lock['sha256'];assert cfg['validation_profile']==dict(head='one2one',imgsz=1280,tile=1920,cap=2000)
    assert cfg['score_floor']==.001 and cfg['output_cap']==500 and cfg['overlap']==.25
    coco=read_json(DATA/'coco/val.json');assert len(coco['images'])==40 and len(coco['annotations'])==4491
    canonical=read_jsonl(DATA/'manifest.jsonl');groups={str(r['image_id']):r['group_id'] for r in canonical if r['split']=='val'}
    assert len(set(groups.values()))==8 and set(map(int,groups))=={i['id'] for i in coco['images']}
    audits={};protected=read_json(REPORT/'protected_files.json')
    import torch
    torch.set_num_threads(4)
    for name,row in models.items():
        for field in ['weights','predictions']:
            assert sha(row[field])==row[field+'_sha256'];protected['hashes'][row[field]]=row[field+'_sha256']
        raw=read_jsonl(row['predictions']);records=capped(raw,500);validate_predictions(coco,records,500)
        assert all(p['detector_score']>=.001-1e-9 for r in records for p in r['predictions'])
        ckpt=torch.load(row['weights'],map_location='cpu',weights_only=False);model=ckpt.get('ema') if ckpt.get('ema') is not None else ckpt['model']
        assert list(model.names.values())==LABELS and model.model[-1].nc==8
        row.update(capped_view_sha256=digest(records),profile=cfg['validation_profile'],output_cap=500,score_floor=.001,canonical_labels=LABELS)
        audits[name]=dict(images=len(records),GT=len(coco['annotations']),raw_counts=[len(r['predictions']) for r in raw],capped_counts=[len(r['predictions']) for r in records],min_retained_score=min(p['detector_score'] for r in records for p in r['predictions']),label_names=list(model.names.values()),head_classes=model.model[-1].nc,source_not_threshold_filtered=True,proof='Frozen V3 prediction creation code keeps raw floor0.001 proposals; sort/cap500 precedes thresholding; code hashes verified',capped_view_sha256=row['capped_view_sha256'])
        del ckpt,model
    for p,h in read_json(V3/'selected_bundle_manifest.json')['code_hashes'].items():assert sha(ROOT/p)==h
    for p,h in b['evaluator_hashes'].items():assert sha(ROOT/p)==h
    write_json(REPORT/'protected_files.json',protected)
    manifest=dict(at=now(),plan_sha256=sha(PLAN),annotations=str(DATA/'coco/val.json'),annotations_sha256=sha(DATA/'coco/val.json'),source_manifest_sha256=sha(DATA/'manifest.jsonl'),models=models,image_groups=groups,group_identity='inferred source groups, not verified patients',profile_provenance_sha256=sha(ROOT/'configs/skin_multicondition_v3/protocol.json'),runtime_source_sha256=sha(ROOT/'scripts/skin_multicondition_v2/inference.py'),historical_test_used=False)
    write_json(REPORT/'input_manifest.json',manifest);write_json(REPORT/'cache_audit.json',dict(status='PASS',models=audits,order='raw -> descending stable score sort -> cap500 -> class threshold >=',matching='same-class greedy descending score IoU0.5 one-to-one; tie GT order preserved',no_prediction_source_modified=True))
    task(1,'DONE','input_manifest.json; cache_audit.json; all3 weights/predictions/labels/profile verified')
    task(2,'IN_PROGRESS','Reproduce exact old operating point counts and raw AP')
    result={}
    for name,row in models.items():
        records=capped(read_jsonl(row['predictions']),500);old=b['deployed'] if name=='B0' else read_json(row['old_metrics'])
        point=operating(coco,records,row['old_thresholds']);gt,fp=classify_errors(coco,records,row['old_thresholds']);dense=coco_metrics(coco,validate_predictions(coco,records,500),500)
        assert point['counts']==old['point']['counts']
        for label in LABELS:
            for key,value in point['per_class'][label].items():assert abs(value-old['point']['per_class'][label][key])<=1e-6
        for key in ['micro_recall','precision','macro_F1','macro_recall','FP_per_image']:assert abs(point[key]-old['point'][key])<=1e-6
        assert dict(Counter(r['kind'] for r in gt))==old['GT_errors'] and dict(Counter(r['kind'] for r in fp))==old['FP_errors']
        assert abs(dense['AP50_95']-old['dense']['AP50_95'])<=1e-6 and abs(dense['AP50']-old['dense']['AP50'])<=1e-6
        cache=Cache(coco,records);metrics=cache.metrics(row['old_thresholds'])
        assert metrics['TP']==point['counts']['TP'] and metrics['FP']==point['counts']['FP']
        for s in SIZES:assert metrics['per_size'][s]['TP']==old['size'][s]['TP'] and metrics['per_size'][s]['GT']==old['size'][s]['GT']
        result[name]=dict(status='PASS',metrics=metrics,dense=dense,GT_errors=old['GT_errors'],FP_errors=old['FP_errors'],completely_missed=old['completely_missed'],tolerance=1e-6)
    write_json(REPORT/'reproduction.json',dict(at=now(),status='PASS',models=result));task(2,'DONE','reproduction.json: exact TP/FP/FN and size counts; floats/AP within1e-6')
    diagnose(coco,models)
    print('V3.1 INPUTS AND REPRODUCTION PASS',flush=True)

def diagnose(coco,models):
    task(3,'IN_PROGRESS','Trace old B0-correct protected lesions and candidate proposal evidence')
    recs={n:capped(read_jsonl(m['predictions']),500) for n,m in models.items()};caches={n:Cache(coco,r) for n,r in recs.items()}
    hits={n:c.matched_ids(models[n]['old_thresholds']) for n,c in caches.items()};byim={n:{r['image_id']:r for r in rs} for n,rs in recs.items()};rows=[]
    for name in ['C0','A1']:
        for aid,g in caches['B0'].ann.items():
            if g['cls'] not in PROTECTED:continue
            old=aid in hits['B0'];new=aid in hits[name]
            if old==new:continue
            ps=byim[name][g['image_id']]['predictions'];overlap=iou([p['bbox_xyxy'] for p in ps],[g['box']])[:,0]
            same=[j for j,p in enumerate(ps) if p['class_id']==g['cls']]
            loc=[j for j in same if overlap[j]>=.5];kept=[j for j in loc if ps[j]['detector_score']>=models[name]['old_thresholds'][g['cls']]]
            wrong=[j for j,p in enumerate(ps) if p['class_id']!=g['cls'] and overlap[j]>=.5]
            related=max(loc,key=lambda j:ps[j]['detector_score']) if loc else max(range(len(ps)),key=lambda j:overlap[j]) if ps else None
            reason='recovered' if new else 'correct_class_box_below_threshold' if loc and not kept else 'one_to_one_competition' if kept else 'wrong_class_at_IoU05' if wrong else 'same_class_localization_IoU01_05' if any(overlap[j]>=.1 for j in same) else 'wrong_class_and_localization' if len(overlap) and overlap.max()>=.1 else 'no_box_IoU01_in_retained_raw_cache'
            p=ps[related] if related is not None else None
            rows.append(dict(model=name,change='lost' if old else 'recovered',image_id=g['image_id'],GT_id=aid,label=LABELS[g['cls']],size=g['size'],GT_box=json.dumps(g['box']),threshold=models[name]['old_thresholds'][g['cls']],related_prediction_index=related,related_box=json.dumps(p['bbox_xyxy']) if p else '',related_class=p['class_id'] if p else '',related_score=p['detector_score'] if p else '',IoU=float(overlap[related]) if p else '',correct_class_raw_candidates=len(loc),reason=reason))
    write_csv(REPORT/'lost_recovered.csv',rows,list(rows[0]))
    repro=read_json(REPORT/'reproduction.json');lines=['# V3.1 chẩn đoán trước tìm ngưỡng','', 'Dùng đúng các ngưỡng cũ của V3; chưa tối ưu mới. Chỉ xem40 ảnh val, không mở test lịch sử.','']
    for n in ['C0','A1']:
        counts=Counter(r['reason'] for r in rows if r['model']==n and r['change']=='lost')
        lines += [f'## {n}', '',f'Các nodule/sẹo B0 nhận đúng bị mất: {dict(counts)}.',f"GT taxonomy đầy đủ: {repro['models'][n]['GT_errors']}; FP taxonomy: {repro['models'][n]['FP_errors']}.",'']
    lines += ['Chi tiết từng GT/box/score/lớp/IoU tại lost_recovered.csv. Box đúng lớp và IoU đủ nhưng dưới ngưỡng là đối tượng ngưỡng có thể phục hồi; matching một-một vẫn có thể gây cạnh tranh. Box sai loại hoặc lệch vị trí không tự trở thành đúng chỉ vì hạ ngưỡng lớp GT. Không có box trong cache không phải chứng minh model không bao giờ tạo được box ở profile khác.', '', 'Background FP chỉ là không ghép được với annotation hiện có; không xác minh da sạch, không tạo hard-negative label. Nguồn nhãn giữ nguyên.']
    (REPORT/'error_diagnosis.md').write_text('\n'.join(lines)+'\n',encoding='utf8');task(3,'DONE','error_diagnosis.md; lost_recovered.csv: trace every changed protected-class GT')

def lock():
    assert not (CONFIG/'protocol.json').exists(),'Never change locked V3.1 search protocol'
    coco,recs,manifest=load_inputs();mapping=manifest['image_groups'];groups=sorted(set(mapping.values()));assert len(groups)==8
    ids=sorted(i['id'] for i in coco['images']);folds=[]
    for i,g in enumerate(groups):
        held=[x for x in ids if mapping[str(x)]==g];fit=[x for x in ids if x not in held];assert not set(held)&set(fit)
        folds.append(dict(name=f'logo_{i}',group=g,fit_ids=fit,held_ids=held))
    write_json(REPORT/'fold_manifest.json',dict(groups=groups,folds=folds,group_mapping=mapping,unit='inferred source group, not verified patient',validation_checkpoint_selection_bias_remains=True))
    subsets=[dict(name='full',fit_ids=ids,held_ids=[])]+folds;grids={}
    for name,records in recs.items():
        grids[name]={}
        for sub in subsets:
            c,rs=subset(coco,records,sub['fit_ids']);f1=fit_thresholds(c,rs,'val');gt=Counter(a['category_id']-1 for a in c['annotations']);grid=[];unsupported=[]
            for k in range(8):
                if not gt[k]:grid.append([.25]);unsupported.append(k);f1[k]=.25;continue
                scores=[p['detector_score'] for r in rs for p in r['predictions'] if p['class_id']==k]
                vals={.001,1.,float(f1[k])}
                if scores:vals.update(float(x) for x in np.quantile(scores,np.linspace(0,1,65),method='linear'))
                for initial in [.01,.05,.15,.35,.65]:
                    if len(vals)<70:vals.add(initial)
                assert len(vals)<=70;grid.append(sorted(vals))
            initials=[[v]*8 for v in [.01,.05,.15,.35,.65]]+[f1]
            indices=[[min(range(len(grid[k])),key=lambda j:(abs(grid[k][j]-t[k]),grid[k][j])) for k in range(8)] for t in initials]
            grids[name][sub['name']]=dict(grids=grid,initial_indices=indices,max_F1=f1,unsupported_classes=unsupported,fit_ids=sub['fit_ids'],held_ids=sub['held_ids'])
    write_json(CONFIG/'threshold_grids.json',grids)
    protocol=dict(version='3.1',at=now(),plan_sha256=sha(PLAN),input_manifest_sha256=sha(REPORT/'input_manifest.json'),fold_manifest_sha256=sha(REPORT/'fold_manifest.json'),grid_sha256=sha(CONFIG/'threshold_grids.json'),models=['B0','C0','A1'],subsets=[s['name'] for s in subsets],labels=LABELS,profile=manifest['models']['B0']['profile'],floor=.001,output_cap=500,cap_before_threshold=True,score_comparison='>=',matching='original evaluator class-wise greedy IoU0.5, stable descending scores, same annotation tie order',
        grids='65 linear score quantiles on calibration subset + endpoints0.001/1 + calibration maxF1; append initial constants in order0.01/0.05/0.15/0.35/0.65 only while room<=70; deduplicate; nearest mapping tie chooses lower threshold; no held subset score/label used',
        search=dict(algorithm='coordinate ascent',starts=6,rounds_max=6,class_order=list(range(8)),evaluations_max=21000,problems_max=27,early_stop='one whole round without change',every_tested_vector_counts=True,threshold_tie='lexicographically smallest vector in classID0..7 order',rank='feasible first; among infeasible min normalized total violation; then maxJ, macro-recall8, small recall, lowerFP/image, lexicographic threshold',J='min(deltaR/.02,deltaSmall/.02,deltaPrecision/.01,deltaFP/(.05*referenceFP)); skip undefined smallGT and zeroFP relative component, mark unsupported',reference='B0 deployed thresholds on same calibration subset',normalization='recall/precision/F1 violations divided by.01; FP violation by max(1,.05*referenceFP/image)'),
        feasible=dict(recall_loss=0,small_loss=0,precision_loss=0,FP_increase=0,nodule_recall_loss=0,hypertrophic_recall_loss=0,atrophic_recall_loss=.01,protected_precision_loss=.02,other_recall_loss=.02,macro_acne_loss=0,macro_F1_loss=0),
        gates=dict(recall_gain=.02,small_gain=.02,precision_gain=.01,FP_relative_reduction=.05,nodule_recall_loss=0,hypertrophic_recall_loss=0,atrophic_recall_loss=.01,protected_precision_loss=.02,other_recall_loss=.02,macro_acne_loss=0,macro_F1_loss=0,AP_drop=0),
        compare_new_weights=dict(recall_gain_vs_B0new=.01,small_loss=0,precision_loss=0,FP_increase=0,nodule_recall_loss=0,hypertrophic_recall_loss=0,atrophic_recall_loss=.01,protected_precision_loss=.02,applies_in_both_full_and_crossfit=True),
        selection='Require full-val and merged held-group gates; no unsupported protected calibration class; prefer B0-new if it passes and newweights do not beat it; among qualifying C0/A1 max full-val J then stated tie-break then model order C0,A1; select at most1; no selection from individual held folds',
        unsupported_class=dict(threshold=.25,status='UNSUPPORTED_CLASS_IN_CALIBRATION',no_borrowing_held_labels=True),
        bootstrap=dict(repeats=2000,seed=2026,unit='eight inferred groups',paired=True,empty_GT_resample='exclude undefined metric only, report valid replicates; never replace with0/1'),
        limits=dict(CPU_only=True,analysis_seconds=14400,artifact_GiB=2,no_training=True,no_test=True,no_live_API=True,no_active_serving_change=True),
        numerical_tolerance=1e-12,partial_failure='INCOMPLETE_BUDGET or BLOCKED_TECHNICAL; no new starts/grid/seed',technical_reference='https://scikit-learn.org/stable/modules/classification_threshold.html')
    write_json(CONFIG/'protocol.json',protocol)
    write_json(REPORT/'protocol_lock.json',dict(at=now(),protocol_sha256=sha(CONFIG/'protocol.json'),grid_sha256=sha(CONFIG/'threshold_grids.json'),before_any_new_threshold_search=True,after_old_point_diagnosis=True))
    task(4,'DONE','protocol.json; threshold_grids.json; protocol_lock.json; fold_manifest.json (27 predefined problems)')
    print('V3.1 PROTOCOL LOCKED BEFORE SEARCH',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','lock']);a=p.parse_args()
    with session(a.action):prepare() if a.action=='prepare' else lock()
