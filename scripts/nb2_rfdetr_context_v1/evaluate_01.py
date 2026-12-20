"""Frozen historical search with two singleton B0 grids for both system arms."""
from collections import Counter
import numpy as np
from .common import *
from scripts.skin_multicondition_v4.cache import Cache,metric_counts
from scripts.skin_multicondition_v4.objective import Objective
from scripts.skin_multicondition_v4.gates import gate
from scripts.skin_multicondition_v1.evaluation.evaluator import fit_thresholds,coco_metrics,validate_predictions
from scripts.c2_ft2_b0_routing_v1.common import THRESHOLDS

OUT=RF/'continuation_01'
MODELS=['B0','FT2_2026','C2_historical','C2_refit','NB2_detector','NB2_system']

def search(coco,records,cache,baseline_cache,ids,held,out,fixed=None):
    fixed=fixed or {};iset=set(ids)
    sub=dict(coco,images=[x for x in coco['images'] if x['id'] in iset],annotations=[a for a in coco['annotations'] if a['image_id'] in iset])
    rs=[r for r in records if r['image_id'] in iset];f1=fit_thresholds(sub,rs,'val');support=Counter(a['category_id']-1 for a in sub['annotations']);grids=[];unsupported=[]
    for k in range(8):
        if k in fixed:grids.append([fixed[k]]);continue
        if not support[k]:grids.append([.25]);unsupported.append(k);f1[k]=.25;continue
        scores=[p['detector_score'] for r in rs for p in r['predictions'] if p['class_id']==k]
        vals={.001,1.,float(f1[k])}
        if scores:vals.update(float(x) for x in np.quantile(scores,np.linspace(0,1,65),method='linear'))
        for initial in [.01,.05,.15,.35,.65]:
            if len(vals)<70:vals.add(initial)
        assert len(vals)<=70;grids.append(sorted(vals))
    initial_thresholds=[[v]*8 for v in [.01,.05,.15,.35,.65]]+[f1]
    initials=[[min(range(len(grids[k])),key=lambda j:(abs(grids[k][j]-th[k]),grids[k][j])) for k in range(8)] for th in initial_thresholds]
    table=cache.table(grids,ids);gt,sz=cache.denominators(ids);ref=baseline_cache.metrics(THRESHOLDS,ids);obj=Objective(ref,gt,sz,len(ids))
    trace=[];values=[];calls=0;starts=[]
    def score(ix):
        nonlocal calls
        assert calls+len(ix)<=21000
        counts=np.stack([table[k][ix[:,k]] for k in range(8)],axis=1);vv,_,_=obj.batch(counts)
        calls+=len(ix);trace.extend(ix.tolist());values.extend(vv.tolist())
        # Exact historical rank, including macro-recall before tiny recall.
        ranks=[(int(v[7]<=0),-v[7],v[8],v[4],v[1] if np.isfinite(v[1]) else -1.,-v[3],*[-grids[k][row[k]] for k in range(8)]) for row,v in zip(ix,vv)]
        return ranks,vv
    best=None;best_rank=None
    for initial in initials:
        ix=np.array(initial,dtype=np.int64);rr,vv=score(ix[None]);rank=rr[0];rounds=0
        for rnd in range(6):
            before=ix.copy()
            for k in range(8):
                trial=np.tile(ix,(len(grids[k]),1));trial[:,k]=np.arange(len(trial));ranks,vv=score(trial)
                win=max(range(len(trial)),key=lambda j:ranks[j]);ix=trial[win];rank=ranks[win]
            rounds=rnd+1
            if np.array_equal(before,ix):break
        starts.append(dict(initial=initial,final=ix.tolist(),rounds=rounds,evaluations=calls))
        if best_rank is None or rank>best_rank:best=ix.copy();best_rank=rank
    thresholds=[grids[k][best[k]] for k in range(8)]
    assert all(thresholds[k]==v for k,v in fixed.items())
    counts=cache.counts(thresholds,ids);v,names,viol=obj.batch(counts[None]);v=v[0]
    result=dict(at=now(),thresholds=thresholds,fit_ids=ids,held_ids=held,fit_metrics=cache.metrics(thresholds,ids),
        held_metrics=cache.metrics(thresholds,held) if held else None,J=float(v[8]),normalized_violation=float(v[7]),
        violations=dict(zip(names,viol[0].tolist())),evaluations=calls,starts=starts,unsupported_classes=unsupported,
        fixed_thresholds=fixed,global_optimum_claimed=False,protocol_sha256=sha(OUT/'protocol_lock.json'),grid_sha256=digest(grids))
    out.mkdir(parents=True,exist_ok=True);write_json(out/'result.json',result)
    write_json(out/'grids.json',dict(grids=grids,initial_indices=initials,max_F1=f1,fit_ids=ids,held_ids=held))
    np.savez_compressed(out/'evaluated_vectors.npz',indices=np.asarray(trace,dtype=np.int16),values=np.asarray(values,dtype=np.float64))
    return result

def subset(coco,records,ids):
    ids=set(ids)
    return dict(coco,images=[im for im in coco['images'] if im['id'] in ids],annotations=[a for a in coco['annotations'] if a['image_id'] in ids]),[r for r in records if r['image_id'] in ids]

def group_metrics(cache,thresholds,ids,classes):
    mask=np.array([k in classes for k in range(8)],int);counts=cache.counts(thresholds,ids)*mask[:,None];gt,_=cache.denominators(ids)
    sizes=['lt8px','8to16px','16to32px','ge32px']
    # Use the evaluator's exact named size bins rather than inferred pixel thresholds.
    from scripts.skin_multicondition_v4.common import SIZES
    sz=np.array([sum(g['size']==s and g['cls'] in classes and g['image_id'] in ids for g in cache.ann.values()) for s in SIZES])
    return metric_counts(counts,gt*mask,sz,len(ids))

def condition_set(metrics,aps,reference):
    a,b=metrics['NB2_system']['S0'],metrics[reference]['S0'];e=1e-12
    conditions=dict(recall_gain=a['recall']-b['recall']>=.01-e,tiny_gain=a['small_recall']-b['small_recall']>=.02-e,
        precision=a['precision']>=b['precision']-e,FP_per_image=a['FP_per_image']<=b['FP_per_image']+e,
        AP50_95=aps['NB2_system']['S0']['AP50_95']>=aps[reference]['S0']['AP50_95']-e,
        B0_TP=all(a['per_class'][k]['TP']>=b['per_class'][k]['TP'] for k in B0_CLASSES),
        B0_precision=all(a['per_class'][k]['precision']>=b['per_class'][k]['precision']-.02-e for k in B0_CLASSES),
        other_class_recall=all(a['per_class'][k]['recall']>=b['per_class'][k]['recall']-.02-e for k in PRIMARY),
        S3_recall=metrics['NB2_system']['S3']['recall']>metrics[reference]['S3']['recall']+e,
        S3_tiny=metrics['NB2_system']['S3']['small_recall']>metrics[reference]['S3']['small_recall']+e)
    return dict(conditions=conditions,all_pass=all(conditions.values()),deltas={k:a[k]-b[k] for k in ['recall','small_recall','precision','FP_per_image','macro_F1']},AP50_95_delta=aps['NB2_system']['S0']['AP50_95']-aps[reference]['S0']['AP50_95'])

def main():
    assert read_json(OUT/'training_summary.json')['status']=='COMPLETE'
    assert read_json(OUT/'inference_summary.json')['status']=='PASS'
    assert not (OUT/'metrics.json').exists(),'evaluation already exists'
    t=time.perf_counter();ct=time.process_time();coco=read_json(DATA/'coco/val.json')
    folds=read_json(ROOT/'reports/skin_multicondition_v3_1/fold_manifest.json')['folds'];ids=sorted(im['id'] for im in coco['images']);ids3=[i for i in ids if i not in [155,86]]
    recs=dict(B0=read_jsonl(ROOT/'reports/full_train_lr_pilot_v1/validation/B0/predictions.jsonl'),
        FT2_2026=read_jsonl(ROOT/'reports/ft2_shifted_context_v1/validation/FT2/predictions.jsonl'),
        C2_historical=read_jsonl(ROOT/'reports/c2_ft2_b0_routing_v1/predictions/predictions.jsonl'),
        NB2_detector=read_jsonl(OUT/'predictions/NB2.jsonl'),NB2_system=read_jsonl(OUT/'predictions/NB2-system.jsonl'))
    recs['C2_refit']=recs['C2_historical']
    caches={k:Cache(coco,v) for k,v in recs.items()};res={k:{} for k in recs}
    old=dict(B0=('reports/post_pilot_inference_audit_v1/threshold_search','B0_P0'),
        FT2_2026=('reports/ft2_shifted_context_v1/threshold_search','FT2'),
        C2_historical=('reports/c2_ft2_b0_routing_v1/threshold_search','C2'))
    for name,fit,held in [('full',ids,[])]+[(f['name'],f['fit_ids'],f['held_ids']) for f in folds]:
        assert not set(fit)&set(held)
        for model,(d,pre) in old.items():res[model][name]=read_json(ROOT/d/f'{pre}_{name}/result.json')
        fixed={k:res['C2_historical'][name]['thresholds'][k] for k in B0_CLASSES}
        for model in ['C2_refit','NB2_detector','NB2_system']:
            assert time.perf_counter()-t<7000,'INCOMPLETE_RESOURCE: CPU evaluation budget'
            res[model][name]=search(coco,recs[model],caches[model],caches['B0'],fit,held,OUT/f'threshold_search/{model}_{name}',fixed if model!='NB2_detector' else None)
            print('SEARCH',model,name,'evaluations',res[model][name]['evaluations'],flush=True)
    held_maps={k:{iid:res[k][f['name']]['thresholds'] for f in folds for iid in f['held_ids']} for k in recs}
    for k in ['C2_refit','NB2_system']:
        assert all(held_maps[k][i][c]==held_maps['C2_historical'][i][c] for i in ids for c in B0_CLASSES)
    metrics={};aps={};pc=[];comparison=[]
    for model in MODELS:
        metrics[model]={};aps[model]={}
        for scope,ss,th in [('S0',ids,held_maps[model]),('S3',ids3,held_maps[model]),('full40_refit',ids,res[model]['full']['thresholds'])]:
            co,rr=subset(coco,recs[model],ss)
            ap=coco_metrics(co,validate_predictions(co,rr,500),500);aps[model][scope]=ap
            m=caches[model].metrics(th,ss)
            m['six_primary']=group_metrics(caches[model],th,ss,PRIMARY)
            m['B0_two_classes']=group_metrics(caches[model],th,ss,B0_CLASSES)
            metrics[model][scope]=m
            pc.extend(dict(model=model,scope=scope,class_id=k,**v,AP50=ap['per_class'][v['label']]['AP50'],AP50_95=ap['per_class'][v['label']]['AP50_95']) for k,v in enumerate(m['per_class']))
            comparison.append(dict(model=model,scope=scope,**{k:m[k] for k in ['TP','FP','FN','GT','recall','small_recall','precision','FP_per_image','macro_F1']},AP50=ap['AP50'],AP50_95=ap['AP50_95']))
    assert (metrics['C2_historical']['S0']['TP'],metrics['C2_historical']['S0']['FP'])==(1962,2306)
    assert (metrics['C2_historical']['S3']['TP'],metrics['C2_historical']['S3']['FP'])==(1802,2099)
    write_csv(OUT/'per_class_metrics.csv',pc,list(pc[0]));write_csv(OUT/'comparison.csv',comparison,list(comparison[0]))
    tests={ref:condition_set(metrics,aps,ref) for ref in ['C2_refit','C2_historical']}
    if all(x['all_pass'] for x in tests.values()):verdict='PROMISING_ONE_SEED'
    else:
        a,b=metrics['NB2_system']['S0'],metrics['C2_refit']['S0']
        any_gain=any(a[k]>b[k]+1e-12 for k in ['recall','small_recall','precision']) or a['FP_per_image']<b['FP_per_image']-1e-12 or aps['NB2_system']['S0']['AP50_95']>aps['C2_refit']['S0']['AP50_95']+1e-12
        verdict='TRADEOFF' if any_gain else 'NO_IMPROVEMENT'
    legacy={}
    bfixed=caches['B0'].metrics(THRESHOLDS)
    for model in ['NB2_detector','NB2_system','C2_refit']:
        a=metrics[model];b=metrics['B0'];ap=aps[model]['S0']['AP50_95'];bp=aps['B0']['S0']['AP50_95']
        legacy[model]=dict(full_vs_deployed=gate(a['full40_refit'],bfixed,ap,bp),full_vs_B0_refit=gate(a['full40_refit'],b['full40_refit'],ap,bp,True),held_vs_deployed=gate(a['S0'],bfixed,ap,bp),held_vs_B0_refit=gate(a['S0'],b['S0'],ap,bp,True))
    write_json(OUT/'metrics.json',dict(at=now(),status='COMPLETE',primary='S0 merged-held fit35/held5 x8 development analysis',metrics=metrics,AP=aps,thresholds=held_maps,
        full_fit_role='descriptive only, no model/checkpoint selection',S3='exclude155/86 from held without refit',legacy_gates=legacy))
    write_json(OUT/'decision.json',dict(at=now(),status=verdict,tests=tests,rule_sha256=sha(CF/'effective_config.json'),
        historical_replacement_veto='conservative predeclared requirement: all guards also pass vs historical C2',quality_criteria_changed=False))
    transitions=[];by_image=[];by_group=[]
    group={i:f['name'] for f in folds for i in f['held_ids']}
    base=caches['C2_refit'].matched_ids(held_maps['C2_refit']);cand=caches['NB2_system'].matched_ids(held_maps['NB2_system']);historical=caches['C2_historical'].matched_ids(held_maps['C2_historical'])
    for aid,g in sorted(caches['B0'].ann.items()):
        transitions.append(dict(image_id=g['image_id'],group=group[g['image_id']],annotation_id=aid,class_id=g['cls'],label=LABELS[g['cls']],size=g['size'],
            C2_refit_TP=aid in base,NB2_TP=aid in cand,C2_historical_TP=aid in historical,
            transition='gain' if aid in cand and aid not in base else 'loss' if aid in base and aid not in cand else 'retained_TP' if aid in base else 'retained_FN',S3_included=g['image_id'] in ids3))
    write_csv(OUT/'GT_transitions.csv',transitions,list(transitions[0]))
    for typ,keys in [('image_id',ids),('group',sorted(set(group.values()))),('size',sorted(set(x['size'] for x in transitions)))]:
        rows=[]
        for key in keys:
            z=[x for x in transitions if x[typ]==key]
            rows.append(dict(**{typ:key},GT=len(z),gain=sum(x['transition']=='gain' for x in z),loss=sum(x['transition']=='loss' for x in z),net_TP=sum(x['NB2_TP']-x['C2_refit_TP'] for x in z)))
        write_csv(OUT/f'GT_transitions_by_{typ}.csv',rows,list(rows[0]))
    # B0 competition: operate on proposal indices, separately before/after global cap.
    traces=read_jsonl(OUT/'merge_trace.jsonl');caprows=[]
    for tr in traces:
        iid=tr['image_id'];th=held_maps['C2_historical'][iid]
        for k in B0_CLASSES:
            before=[i for i in tr['NMS'] if tr['selected'][i]['class_id']==k]
            after=[i for i in tr['top500'] if tr['selected'][i]['class_id']==k]
            caprows.append(dict(image_id=iid,class_id=k,after_NMS=len(before),after_top500=len(after),cap_removed=len(set(before)-set(after)),
                above_threshold_removed=sum(tr['selected'][i]['detector_score']>=th[k] for i in set(before)-set(after)),threshold=th[k]))
    write_csv(OUT/'B0_top500_audit.csv',caprows,list(caprows[0]))
    write_json(OUT/'evaluation_sessions.json',dict(at=now(),wall_seconds=time.perf_counter()-t,CPU_process_seconds=time.process_time()-ct,status='COMPLETE'))
    print('DECISION',verdict,'CPU_wall',time.perf_counter()-t,flush=True)

if __name__=='__main__':main()
