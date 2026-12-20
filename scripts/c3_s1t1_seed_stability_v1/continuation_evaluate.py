"""Fixed S1/T1 for both new EMA60s; verified old2026 and fixed baselines.

CPU-only process, no checkpoint loading, no test split. All definitions precede
new quality results. Searches reuse historical functions, not approximations.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
from collections import Counter
import numpy as np
from .continuation_common import *
from scripts.c3_inference_policy_v1.backend import Cache,load_raw,merge_trace,record,subset,compare_metrics,gate,coco_metrics,validate_predictions,THRESHOLDS,anchored_results
from scripts.c3_inference_policy_v1.selector import source_budget
import scripts.c3_inference_policy_v1.search as search
import scripts.nb2_rfdetr_context_v1.evaluate_01 as historical_search
from scripts.post_pilot_inference_audit_v1.engine import unpack
from scripts.post_pilot_inference_audit_v1.grid import p0_windows
search.RF=RF;historical_search.OUT=RF
EPS=1e-12
SEEDS=[2026,43,44]
KEYS=['TP','FP','FN','GT','recall','small_recall','precision','FP_per_image','macro_F1']
AGGREGATE=['recall_gain_0.01','tiny_gain_0.02','precision_no_drop','FP_per_image_no_increase','AP50_95_no_drop']

def new_raw(s,im):
    path=(ROOT/'runs/nb2_rfdetr_context_v1/continuation_01/raw/NB2' if s==2026 else UF/f'seed{s}/raw/NB2')/f'{im["id"]}.npz'
    with np.load(path,allow_pickle=False) as z:
        assert z['windows'].tolist()==[list(w) for w in p0_windows(im['width'],im['height'])]
        pp=unpack(z)
    for i,p in enumerate(pp):
        assert 0<=p['class_id']<8 and p['detector_score']>=.001
        b=p['bbox_xyxy'];assert np.isfinite(b).all() and 0<=b[0]<b[2]<=im['width'] and 0<=b[1]<b[3]<=im['height']
        p.update(source='NB2',raw_index=i)
    return pp

def tests(a,b,ap,bap,c38,b38):
    d={}
    def ge(k,x,y):d[k]=bool(x>=y-EPS) if x is not None and y is not None else False
    ge(AGGREGATE[0],a['recall']-b['recall'],.01);ge(AGGREGATE[1],a['small_recall']-b['small_recall'],.02)
    ge(AGGREGATE[2],a['precision'],b['precision']);ge(AGGREGATE[3],b['FP_per_image'],a['FP_per_image']);ge(AGGREGATE[4],ap['AP50_95'],bap['AP50_95'])
    guards={}
    for k in [4,7]:
        x,y=a['per_class'][k],b['per_class'][k]
        guards[f'TP_{LABELS[k]}']=bool(x['TP']>=y['TP'])
        guards[f'precision_{LABELS[k]}_drop_le0.02']=bool(x['precision']>=y['precision']-.02-EPS)
    for k in [0,1,2,3,5,6]:guards[f'recall_{LABELS[k]}_drop_le0.02']=bool(a['per_class'][k]['recall']>=b['per_class'][k]['recall']-.02-EPS)
    secondary=dict(VAL38_recall_positive=c38['recall']>b38['recall']+EPS,VAL38_tiny_positive=c38['small_recall']>b38['small_recall']+EPS)
    return dict(aggregate=d,class_guards=guards,secondary=secondary,aggregate_pass=all(d.values()),class_guards_pass=all(guards.values()),
        all_goals_pass=all([*d.values(),*guards.values(),*secondary.values()]),
        deltas={k:a[k]-b[k] for k in KEYS},AP50_95_delta=ap['AP50_95']-bap['AP50_95'])

def table(path,rows):
    assert rows,path
    write_csv(RF/path,rows,list(rows[0]))

def main():
    assert not (RF/'metrics.json').exists()
    assert read_json(RF/'execution_lock.json')['status']=='LOCKED'
    for p,h in read_json(RF/'execution_lock.json')['hashes'].items():assert sha(ROOT/p)==h,p
    assert all(read_json(RF/f'seed{s}/inference_summary.json')['status']=='PASS' for s in [43,44])
    protected_check();t=time.perf_counter();ct=time.process_time()
    def check():
        assert time.perf_counter()-t<10200,'INCOMPLETE_RESOURCE: CPU-only phase budget'
        storage()
    coco=read_json(DATA/'coco/val.json');ims=sorted(coco['images'],key=lambda im:im['id']);ids=[im['id'] for im in ims]
    scopes=dict(VAL40=ids,VAL38=[i for i in ids if i not in [155,86]])
    folds=read_json(FOLDS)['folds'];group={i:f['group'] for f in folds for i in f['held_ids']};anchors=anchored_results(folds)
    old=read_json(OLD/'metrics.json');oldth=read_json(OLD/'thresholds_by_fold.json')
    baseline_metrics={'C2_historical':old['historical']['C2_historical'],'C2_S1T1':old['metrics']['C2']['S1T1']}
    baseline_AP={'C2_historical':old['historical']['AP_C2_historical'],'C2_S1T1':old['AP']['C2']['S1']}
    caches={};records={};traces={};metrics={};AP={};hm={};results={};legacy={};feasible=[];nodule=[];selector=[]
    c2historical=Cache(coco,read_jsonl(OLD/'predictions/C2_S0.jsonl'))
    c2same=Cache(coco,read_jsonl(OLD/'predictions/C2_S1.jsonl'))
    bhm={i:anchors[f['name']]['thresholds'] for f in folds for i in f['held_ids']}
    bsm={int(i):v for i,v in oldth['held_image_thresholds']['C2']['S1T1'].items()}
    for name,cache,th in [('C2_historical',c2historical,bhm),('C2_S1T1',c2same,bsm)]:
        for sc,ii in scopes.items():assert not compare_metrics(cache.metrics(th,ii),baseline_metrics[name][sc]),(name,sc)
    b0=Cache(coco,read_jsonl(ROOT/'reports/full_train_lr_pilot_v1/validation/B0/predictions.jsonl'))
    bfolder=ROOT/'reports/post_pilot_inference_audit_v1/threshold_search'
    bresults={n:read_json(bfolder/f'B0_P0_{n}/result.json') for n in ['full']+[f['name'] for f in folds]}
    b0hm={i:bresults[f['name']]['thresholds'] for f in folds for i in f['held_ids']}
    b_fixed=b0.metrics(THRESHOLDS);b_full=b0.metrics(bresults['full']['thresholds']);b_held=b0.metrics(b0hm)
    bap=read_json(ROOT/'reports/nb2_rfdetr_context_v1/continuation_01/metrics.json')['AP']['B0']['S0']['AP50_95']
    for s in SEEDS:
        check();records[s]=[];traces[s]={};full=[]
        for im in ims:
            iid=im['id'];main=new_raw(s,im);bo=load_raw('B0',iid,im)
            pp=[p for p in main if p['class_id']!=4]+[p for p in bo if p['class_id']==4]
            keep,cap,top=merge_trace(pp);chosen,meta=source_budget(pp,keep,1)
            rec=record(iid,im['width'],im['height'],pp,chosen)
            assert all((p['source']=='B0')==(p['class_id']==4) for p in rec['predictions'])
            records[s].append(rec);full.append(record(iid,im['width'],im['height'],pp,keep))
            traces[s][iid]=dict(predictions=pp,NMS=keep,S1=chosen)
            selector.append(dict(seed=s,image_id=iid,full_NMS=len(keep),selected=len(chosen),beyond2000=sum(i not in set(cap) for i in chosen),**meta))
            folder=RF/f'seed{s}/selector_trace';folder.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(folder/f'{iid}.npz',NMS=np.asarray(keep,np.int32),S1=np.asarray(chosen,np.int32),source=np.asarray([int(p['source']=='B0') for p in pp],np.uint8),raw_index=np.asarray([p['raw_index'] for p in pp],np.int32))
        caches[s]=Cache(coco,records[s]);fullcache=Cache(coco,full)
        if s==2026:
            reference=read_jsonl(OLD/'predictions/C3_S1.jsonl')
            for a,b in zip(records[s],reference):
                for k in ['image_id','predictions']:assert a[k]==b[k]
            hm[s]={int(i):v for i,v in oldth['held_image_thresholds']['C3']['S1T1'].items()}
            results[s]=oldth['results']['C3']['S1T1'];fulltheta=oldth['full40_legacy_only']['C3']['S1T1']
            metrics[s]=old['metrics']['C3']['S1T1'];AP[s]=old['AP']['C3']['S1'];legacy[s]=old['legacy_gates']['C3']['S1T1']
            for sc,ii in scopes.items():assert not compare_metrics(caches[s].metrics(hm[s],ii),metrics[s][sc])
        else:
            results[s]={};fulltheta=None
            for name,fit,held in [('full',ids,[])]+[(f['name'],f['fit_ids'],f['held_ids']) for f in folds]:
                check();assert not set(fit)&set(held)
                out0=RF/f'seed{s}/threshold_search/T0_{name}'
                historical_search.search(coco,records[s],caches[s],b0,fit,held,out0,{4:anchors[name]['thresholds'][4]})
                reference=c2historical.metrics(anchors[name]['thresholds'],fit)
                r=search.T1(coco,caches[s],b0,fit,held,RF/f'seed{s}/threshold_search/T1_{name}',out0/'grids.json',reference)
                assert r['thresholds'][4]==anchors[name]['thresholds'][4]
                if name=='full':fulltheta=r['thresholds']
                else:results[s][name]=r
                print('T1',s,name,r['status'],flush=True)
            hm[s]={i:results[s][f['name']]['thresholds'] for f in folds for i in f['held_ids']}
            metrics[s]={sc:caches[s].metrics(hm[s],ii) for sc,ii in scopes.items()};AP[s]={}
            for sc,ii in scopes.items():
                co,rr=subset(coco,records[s],ii);AP[s][sc]=coco_metrics(co,validate_predictions(co,rr,500),500)
            fullm=caches[s].metrics(fulltheta);heldm=metrics[s]['VAL40'];ap=AP[s]['VAL40']['AP50_95']
            legacy[s]=dict(full_vs_deployed=gate(fullm,b_fixed,ap,bap),full_vs_B0_refit=gate(fullm,b_full,ap,bap,True),held_vs_deployed=gate(heldm,b_fixed,ap,bap),held_vs_B0_refit=gate(heldm,b_held,ap,bap,True))
        jsonl(RF/f'seed{s}/predictions.jsonl',records[s])
        for f in folds:
            r=results[s][f['name']];d=r['feasibility']
            feasible.append(dict(seed=s,fold=f['name'],status=r['status'],feasible=d['combined_feasible'],normalized_violation=d['normalized_violation'],
                base_feasible=d['base_feasible'],added_feasible=d['added_feasible'],fit_ids=json.dumps(f['fit_ids']),held_ids=json.dumps(f['held_ids']),
                evaluations=r['evaluations'],thresholds=json.dumps(r['thresholds']),no_existence_claim=True))
        matched_full=fullcache.matched_ids(hm[s]);matched=caches[s].matched_ids(hm[s])
        for im in ims:
            iid=im['id'];tr=traces[s][iid];pp=tr['predictions'];before=[i for i in tr['NMS'] if pp[i]['class_id']==4];after=[i for i in tr['S1'] if pp[i]['class_id']==4]
            b={a for a in matched_full if fullcache.ann[a]['image_id']==iid and fullcache.ann[a]['cls']==4};a={a for a in matched if caches[s].ann[a]['image_id']==iid and caches[s].ann[a]['cls']==4}
            mm=caches[s].metrics(hm[s],[iid])['per_class'][4]
            nodule.append(dict(seed=s,image_id=iid,threshold=hm[s][iid][4],NMS_nodule=len(before),selected_nodule=len(after),
                above_threshold_before=sum(pp[i]['detector_score']>=hm[s][iid][4] for i in before),above_threshold_after=sum(pp[i]['detector_score']>=hm[s][iid][4] for i in after),
                TP_before=len(b),TP_after=len(a),FP_after=mm['FP'],lost_GT=json.dumps(sorted(b-a)),gained_GT=json.dumps(sorted(a-b))))
    write_json(RF/'metrics.json',dict(at=now(),metrics=metrics,AP=AP,baseline_metrics=baseline_metrics,baseline_AP=baseline_AP,legacy=legacy,AP_before_threshold=True))
    write_json(RF/'thresholds_by_seed.json',dict(folds=folds,held_thresholds=hm,results=results))
    table('fit_feasibility_by_fold.csv',feasible);table('nodule_selector_audit.csv',nodule);table('selector_counts_by_image.csv',selector)
    judgments={s:{b:tests(metrics[s]['VAL40'],baseline_metrics[b]['VAL40'],AP[s]['VAL40'],baseline_AP[b]['VAL40'],metrics[s]['VAL38'],baseline_metrics[b]['VAL38']) for b in baseline_metrics} for s in SEEDS}
    allagg=all(j['aggregate_pass'] for ss in judgments.values() for j in ss.values())
    patterns={s:{b:j['class_guards'] for b,j in judgments[s].items()} for s in SEEDS}
    status='SEED_SENSITIVE' if not allagg else 'STABLE_AGGREGATE_GAIN_WITH_CLASS_TRADEOFF' if len({digest(p) for p in patterns.values()})==1 else 'STABLE_AGGREGATE_GAIN_WITH_VARIABLE_CLASS_GUARDS'
    dec=dict(at=now(),status=status,judgments=judgments,aggregate_all_three=allagg,all_new_folds_feasible=all(r['feasible'] for r in feasible if r['seed'] in [43,44]),
        preserves_seed2026_status='INFERENCE_GAIN_BUT_SYSTEM_TRADEOFF',no_winner_selected=True,no_deployment=True,scope='development seed stability;3seeds are not3cohorts',
        feasibility_warning='least-violation failed-fold results are descriptive, not a feasible/pass configuration; heuristic search failure is not nonexistence proof',
        protocol_sha256=sha(RF/'protocol_lock.json'))
    write_json(RF/'decision.json',dec)
    rows=[];per=[];gates=[];summary=[];passes=[]
    for s in SEEDS:
        for sc in scopes:
            mm=metrics[s][sc];ap=AP[s][sc]
            row=dict(seed=s,scope=sc,**{k:mm[k] for k in KEYS},AP50=ap['AP50'],AP50_95=ap['AP50_95'],feasible_folds=sum(r['seed']==s and r['feasible'] for r in feasible))
            for b in baseline_metrics:
                row.update({f'delta_{b}_{k}':mm[k]-baseline_metrics[b][sc][k] for k in KEYS})
                row[f'delta_{b}_AP50_95']=ap['AP50_95']-baseline_AP[b][sc]['AP50_95']
            rows.append(row)
            for k,p in enumerate(mm['per_class']):per.append(dict(seed=s,scope=sc,class_id=k,**p,AP50_95=ap['per_class'][p['label']]['AP50_95'],
                **{f'delta_{b}_{name}':p[name]-baseline_metrics[b][sc]['per_class'][k][name] for b in baseline_metrics for name in ['TP','FP','FN','recall','precision']}))
        for b,j in judgments[s].items():
            for kind in ['aggregate','class_guards','secondary']:
                gates.extend(dict(seed=s,family=kind,baseline=b,condition=k,passes=v) for k,v in j[kind].items())
        for comparison,j in legacy[s].items():gates.extend(dict(seed=s,family='legacy',baseline=comparison,condition=k,passes=v) for k,v in j['checks'].items())
    table('metrics_by_seed.csv',rows);table('per_class_by_seed.csv',per);table('gate_status_by_seed.csv',gates)
    for sc in scopes:
        for key in [*KEYS,'AP50','AP50_95']:
            values=np.asarray([r[key] for r in rows if r['scope']==sc],float)
            summary.append(dict(scope=sc,metric=key,seeds=3,mean=float(values.mean()),sample_SD=float(values.std(ddof=1)),minimum=float(values.min()),maximum=float(values.max())))
    table('aggregate_stability.csv',summary)
    pc=[]
    for sc in scopes:
        for k in range(8):
            for key in ['TP','FP','FN','recall','precision','F1','AP50_95']:
                vv=np.asarray([r[key] for r in per if r['scope']==sc and r['class_id']==k],float)
                pc.append(dict(scope=sc,class_id=k,label=LABELS[k],metric=key,seeds=3,mean=float(vv.mean()),sample_SD=float(vv.std(ddof=1)),minimum=float(vv.min()),maximum=float(vv.max())))
    table('per_class_stability.csv',pc)
    for b in baseline_metrics:
        for family in ['aggregate','class_guards','secondary']:
            for cond in judgments[2026][b][family]:passes.append(dict(baseline=b,family=family,condition=cond,passing_seeds=sum(judgments[s][b][family][cond] for s in SEEDS),total_seeds=3))
    table('condition_pass_counts.csv',passes)
    matched={s:caches[s].matched_ids(hm[s]) for s in SEEDS};bm={'C2_historical':c2historical.matched_ids(bhm),'C2_S1T1':c2same.matched_ids(bsm)}
    gt=[]
    for aid,g in sorted(caches[2026].ann.items()):gt.append(dict(annotation_id=aid,image_id=g['image_id'],group=group[g['image_id']],class_id=g['cls'],label=LABELS[g['cls']],size=g['size'],VAL38=g['image_id'] not in [155,86],
        **{f'TP_seed{s}':aid in matched[s] for s in SEEDS},TP_seed_count=sum(aid in matched[s] for s in SEEDS),**{f'TP_{b}':aid in m for b,m in bm.items()}))
    assert len(gt)==4491;table('GT_seed_stability.csv',gt)
    gtsummary=[]
    for sc,ii in scopes.items():
        for k in [-1,*range(8)]:
            rr=[r for r in gt if r['image_id'] in ii and (k<0 or r['class_id']==k)]
            gtsummary.append(dict(scope=sc,class_id=k,label='all' if k<0 else LABELS[k],GT=len(rr),**{f'TP_at_{n}_seeds':sum(r['TP_seed_count']==n for r in rr) for n in range(4)}))
    table('GT_seed_stability_summary.csv',gtsummary)
    image_rows=[];group_rows=[]
    for s in SEEDS:
        for level,buckets in [('image',{str(i):[i] for i in ids}),('group',{str(g):[i for i in ids if group[i]==g] for g in set(group.values())})]:
            for bucket,ii in buckets.items():
                a=caches[s].metrics(hm[s],ii)
                for b,cache,th in [('C2_historical',c2historical,bhm),('C2_S1T1',c2same,bsm)]:
                    m=cache.metrics(th,ii)
                    for k in [-1,*range(8)]:
                        x,y=(a,m) if k<0 else (a['per_class'][k],m['per_class'][k])
                        row=dict(seed=s,baseline=b,bucket=bucket,class_id=k,label='all' if k<0 else LABELS[k],images=len(ii),GT=x['GT'],TP=x['TP'],FP=x['FP'],baseline_TP=y['TP'],baseline_FP=y['FP'],delta_TP=x['TP']-y['TP'],delta_FP=x['FP']-y['FP'])
                        (image_rows if level=='image' else group_rows).append(row)
    table('image_contributions.csv',image_rows);table('group_contributions.csv',group_rows)
    write_json(RF/'reference_reuse_checks.json',dict(status='PASS',seed2026_counts_and_predictions_exact=True,baseline_counts_exact=True,
        old_report_hashes_verified=True,baseline_AP_reused_from_previously_verified_artifact=True,old_status_unchanged=True,protected=protected_check()))
    check();write_json(RF/'evaluation_summary.json',dict(at=now(),status='COMPLETE',CPU_only_wall_seconds=time.perf_counter()-t,CPU_process_seconds=time.process_time()-ct,GPU_seconds=0,GT=4491,independent_images=40,independent_cohorts=1,decision=status))
    print('EVALUATION_COMPLETE',status,flush=True)

if __name__=='__main__':main()
