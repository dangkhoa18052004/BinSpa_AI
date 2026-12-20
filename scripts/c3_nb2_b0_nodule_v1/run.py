"""CPU raw-cache reconstruction, reference checks, one C3 routing and fair refits."""
from .common import *
from collections import Counter
import numpy as np
import torch
torch.set_num_threads(4)
torch.set_default_device('cpu')
def forbidden_checkpoint_load(*args,**kwargs):
    raise RuntimeError('Checkpoint loading is forbidden in this CPU-only cache round')
torch.load=forbidden_checkpoint_load
from scripts.post_pilot_inference_audit_v1.engine import merge_trace,unpack,record
from scripts.post_pilot_inference_audit_v1.grid import p0_windows
from scripts.skin_multicondition_v4.cache import Cache
from scripts.skin_multicondition_v4.gates import gate
from scripts.skin_multicondition_v1.evaluation.evaluator import coco_metrics,validate_predictions
import scripts.nb2_rfdetr_context_v1.evaluate_01 as historical_search
historical_search.OUT=RF # result provenance only; never changes the inherited source file

MODELS=['C2_control','NB2_control','C3']

def load_raw(source,iid,im):
    with np.load(RAW_DIRS[source]/f'{iid}.npz',allow_pickle=False) as z:
        preds=unpack(z)
        if source=='B0':preds=preds[:int(z['n0_pred'])]
        if source=='NB2':assert z['windows'].tolist()==[list(w) for w in p0_windows(im['width'],im['height'])]
    for i,p in enumerate(preds):
        assert 0<=p['class_id']<8 and p['detector_score']>=.001
        box=p['bbox_xyxy'];assert np.isfinite(box).all() and np.isfinite(p['detector_score'])
        assert 0<=box[0]<box[2]<=im['width'] and 0<=box[1]<box[3]<=im['height']
        p.update(source=source,raw_index=i)
    return preds

def select(raw,model):
    if model=='NB2_detector':return list(raw['NB2'])
    primary='FT2' if model=='C2_control' else 'NB2'
    main_classes=set(range(8))-{4} if model=='C3' else set(SIX)
    b0_classes={4} if model=='C3' else {4,7}
    return [p for p in raw[primary] if p['class_id'] in main_classes]+[p for p in raw['B0'] if p['class_id'] in b0_classes]

def merge(iid,im,selected):
    keep,cap,top=merge_trace(selected)
    rec=record(iid,im['width'],im['height'],selected,top)
    assert len(rec['predictions'])<=500
    return rec,dict(selected=selected,NMS=keep,cap2000=cap,top500=top)

def save_trace(model,iid,tr):
    out=RF/'merge_trace'/model;out.mkdir(parents=True,exist_ok=True)
    sources=['NB2','FT2','B0']
    np.savez_compressed(out/f'{iid}.npz',source=np.array([sources.index(p['source']) for p in tr['selected']],np.uint8),
        raw_index=np.array([p['raw_index'] for p in tr['selected']],np.int32),NMS=np.array(tr['NMS'],np.int32),
        cap2000=np.array(tr['cap2000'],np.int32),top500=np.array(tr['top500'],np.int32))

def subset(coco,records,ids):
    ids=set(ids)
    return dict(coco,images=[im for im in coco['images'] if im['id'] in ids],annotations=[a for a in coco['annotations'] if a['image_id'] in ids]),[r for r in records if r['image_id'] in ids]

def old_thresholds(folds):
    result={}
    for model,folder,prefix in [('C2_historical',C2/'threshold_search','C2'),
        ('B0',ROOT/'reports/post_pilot_inference_audit_v1/threshold_search','B0_P0')]:
        result[model]={name:read_json(folder/f'{prefix}_{name}/result.json') for name in ['full']+[f['name'] for f in folds]}
    return result

def maps_from_results(results,folds):
    return {model:{iid:rr[f['name']]['thresholds'] for f in folds for iid in f['held_ids']} for model,rr in results.items()}

def compare_metrics(actual,expected):
    errors=[]
    for k in ['TP','FP','FN','GT']: 
        if actual[k]!=expected[k]:errors.append(k)
    for k in ['recall','small_recall','precision','FP_per_image','macro_F1']:
        if actual[k] is None or expected[k] is None:
            if actual[k]!=expected[k]:errors.append(k)
        elif abs(actual[k]-expected[k])>1e-12:errors.append(k)
    for i,(a,b) in enumerate(zip(actual['per_class'],expected['per_class'])):
        for k in ['TP','FP','FN','GT']:
            if a[k]!=b[k]:errors.append(f'class{i}:{k}')
    return errors

def reproduce(coco,reconstructed,old,thresholds,scopes,check):
    names=dict(C2_historical='C2_control',NB2_detector='NB2_detector',NB2_system='NB2_control')
    references={};ap_checks={};per_checks={}
    for original,rebuilt in names.items():
        cache=Cache(coco,reconstructed[rebuilt]);references[original]=cache
        hm={int(i):v for i,v in old['thresholds'][original].items()}
        per_checks[original]={};ap_checks[original]={}
        for scope,ids in scopes.items():
            check();actual=cache.metrics(hm,ids);expected=old['metrics'][original][scope]
            errors=compare_metrics(actual,expected);assert not errors,(original,scope,errors)
            co,rr=subset(coco,reconstructed[rebuilt],ids);ap=coco_metrics(co,validate_predictions(co,rr,500),500)
            reference=old['AP'][original][scope]
            for k in ['AP50','AP50_95']:assert abs(ap[k]-reference[k])<=1e-9,(original,scope,k)
            for lab in LABELS:
                for k in ['AP50','AP50_95']:assert abs(ap['per_class'][lab][k]-reference['per_class'][lab][k])<=1e-9,(original,scope,lab,k)
            per_checks[original][scope]=dict(status='PASS',TP=actual['TP'],FP=actual['FP'],per_class=actual['per_class'])
            ap_checks[original][scope]=dict(status='PASS',AP50=ap['AP50'],AP50_95=ap['AP50_95'],per_class=ap['per_class'])
        print('REFERENCE_PASS',original,flush=True)
    assert (per_checks['NB2_detector']['S0']['per_class'][7]['TP'],per_checks['NB2_detector']['S0']['per_class'][7]['FP'])==(46,118)
    assert per_checks['NB2_system']['S0']['per_class'][7]['TP']==22
    assert (per_checks['C2_historical']['S0']['per_class'][4]['TP'],per_checks['C2_historical']['S0']['per_class'][4]['FP'])==(17,18)
    write_json(RF/'reference_reproduction.json',dict(at=now(),status='PASS',record_reconstruction='exact core fields and order40/40 for each reference; no operating threshold used before reconstruction',
        metrics=per_checks,AP=ap_checks,required_anchor_checks='PASS',checkpoints_loaded=False,GPU_seconds=0))
    return references

def Q2(metrics,aps,reference):
    a,b=metrics['C3']['S0'],metrics[reference]['S0'];conds={}
    def ge(name,x,y):conds[name]=bool(x>=y-EPS)
    ge('recall_gain_0.01',a['recall']-b['recall'],.01);ge('tiny_gain_0.02',a['small_recall']-b['small_recall'],.02)
    ge('precision_no_drop',a['precision'],b['precision']);ge('FP_per_image_no_increase',b['FP_per_image'],a['FP_per_image'])
    ge('AP50_95_no_drop',aps['C3']['S0']['AP50_95'],aps[reference]['S0']['AP50_95'])
    for k in [4,7]:
        ge(f'TP_{LABELS[k]}',a['per_class'][k]['TP'],b['per_class'][k]['TP'])
        ge(f'precision_{LABELS[k]}_drop_le0.02',a['per_class'][k]['precision'],b['per_class'][k]['precision']-.02)
    for k in SIX:ge(f'recall_{LABELS[k]}_drop_le0.02',a['per_class'][k]['recall'],b['per_class'][k]['recall']-.02)
    conds['S3_recall_positive']=bool(metrics['C3']['S3']['recall']>metrics[reference]['S3']['recall']+EPS)
    conds['S3_tiny_positive']=bool(metrics['C3']['S3']['small_recall']>metrics[reference]['S3']['small_recall']+EPS)
    return dict(conditions=conds,all_pass=all(conds.values()),failed=[k for k,v in conds.items() if not v],
        S0_deltas={k:a[k]-b[k] for k in ['TP','FP','recall','small_recall','precision','FP_per_image','macro_F1']},
        S0_AP50_95_delta=aps['C3']['S0']['AP50_95']-aps[reference]['S0']['AP50_95'])

def decide(metrics,aps):
    a,b=metrics['C3']['S0']['per_class'][7],metrics['NB2_control']['S0']['per_class'][7]
    s,t=metrics['C3']['S3']['per_class'][7],metrics['NB2_control']['S3']['per_class'][7]
    q1=dict(S0_hyp_TP_gain_at_least3=a['TP']-b['TP']>=3,
        S0_hyp_AP50_95_positive=aps['C3']['S0']['per_class']['hypertrophic_scar']['AP50_95']>aps['NB2_control']['S0']['per_class']['hypertrophic_scar']['AP50_95']+EPS,
        S0_hyp_precision_drop_le0_02=a['precision']>=b['precision']-.02-EPS,
        S3_hyp_TP_positive=s['TP']>t['TP'],
        S3_hyp_AP50_95_positive=aps['C3']['S3']['per_class']['hypertrophic_scar']['AP50_95']>aps['NB2_control']['S3']['per_class']['hypertrophic_scar']['AP50_95']+EPS)
    q2={ref:Q2(metrics,aps,ref) for ref in ['C2_control','C2_historical']}
    Q1_pass=all(q1.values());Q2_pass=all(v['all_pass'] for v in q2.values())
    status='PROMISING_FOR_CONFIRMATION' if Q2_pass else 'ROUTING_GAIN_BUT_SYSTEM_TRADEOFF' if Q1_pass else 'NO_USEFUL_GAIN'
    return dict(at=now(),status=status,Q1=dict(passes=Q1_pass,conditions=q1,hyp_TP_delta=a['TP']-b['TP'],hyp_FP_delta=a['FP']-b['FP'],hyp_precision_delta=a['precision']-b['precision']),
        Q2=dict(passes=Q2_pass,comparisons=q2),protocol_sha256=sha(CF/'protocol.json'),criteria_changed=False,
        conclusion_scope='post-validation development routing evidence on reused val40; not independent confirmation')

def analyze(coco,recs,caches,hm,metrics,aps,traces,raw_by_image,scopes,folds):
    group={iid:f['name'] for f in folds for iid in f['held_ids']};trans=[]
    matched={k:caches[k].matched_ids(hm[k]) for k in ['C3','C2_control','NB2_control','C2_historical','NB2_system_historical']}
    for ref in ['NB2_control','C2_control','C2_historical','NB2_system_historical']:
        for aid,g in sorted(caches['C3'].ann.items()):
            a,b=aid in matched['C3'],aid in matched[ref]
            trans.append(dict(reference=ref,image_id=g['image_id'],group=group[g['image_id']],annotation_id=aid,class_id=g['cls'],label=LABELS[g['cls']],size=g['size'],
                baseline_TP=b,C3_TP=a,transition='gain' if a and not b else 'loss' if b and not a else 'retained_TP' if a else 'retained_FN',S3_included=g['image_id'] not in [155,86]))
    write_csv(RF/'GT_transitions.csv',trans,list(trans[0]))
    for field in ['image_id','group','size']:
        rows=[]
        for ref in ['NB2_control','C2_control','C2_historical','NB2_system_historical']:
            for value in sorted({x[field] for x in trans}):
                z=[x for x in trans if x['reference']==ref and x[field]==value]
                rows.append(dict(reference=ref,**{field:value},GT=len(z),gain=sum(x['transition']=='gain' for x in z),loss=sum(x['transition']=='loss' for x in z),net_TP=sum(x['C3_TP']-x['baseline_TP'] for x in z)))
        write_csv(RF/f'GT_transitions_by_{field}.csv',rows,list(rows[0]))
    caprows=[];stage_info={}
    for model in MODELS:
        nodule_NMS_records=[]
        for im in coco['images']:
            iid=im['id'];tr=traces[model][iid]
            indices=[i for i in tr['NMS'] if tr['selected'][i]['class_id']==4]
            nodule_NMS_records.append(record(iid,im['width'],im['height'],tr['selected'],indices))
        before=Cache(coco,nodule_NMS_records);before_ids=before.matched_ids(hm[model]);after_ids={i for i in matched.get(model,caches[model].matched_ids(hm[model])) if caches[model].ann[i]['cls']==4}
        for im in coco['images']:
            iid=im['id'];tr=traces[model][iid];th=hm[model][iid][4]
            sets={s:{(tr['selected'][i]['source'],tr['selected'][i]['raw_index']) for i in tr[s] if tr['selected'][i]['class_id']==4} for s in ['NMS','cap2000','top500']}
            vals={s:sum(tr['selected'][i]['class_id']==4 and tr['selected'][i]['detector_score']>=th for i in tr[s]) for s in ['NMS','cap2000','top500']}
            b={a for a in before_ids if before.ann[a]['image_id']==iid};a={j for j in after_ids if caches[model].ann[j]['image_id']==iid}
            caprows.append(dict(model=model,image_id=iid,nodule_threshold=th,raw_B0_nodule=sum(p['class_id']==4 for p in raw_by_image[iid]['B0']),
                NMS=len(sets['NMS']),cap2000=len(sets['cap2000']),top500=len(sets['top500']),above_threshold_NMS=vals['NMS'],above_threshold_cap2000=vals['cap2000'],above_threshold_top500=vals['top500'],
                cap_removed_above_threshold=vals['NMS']-vals['top500'],TP_before_cap=len(b),TP_after_cap=len(a),lost_GT_ids=json.dumps(sorted(b-a)),gained_GT_ids=json.dumps(sorted(a-b))))
            stage_info[(model,iid)]=sets
    write_csv(RF/'nodule_cap_audit.csv',caprows,list(caprows[0]))
    nod_rows=[r for r in trans if r['class_id']==4]
    write_json(RF/'nodule_summary.json',dict(at=now(),NMS_B0_identity_sets_equal_all=all(stage_info[('C3',i)]['NMS']==stage_info[('NB2_control',i)]['NMS']==stage_info[('C2_control',i)]['NMS'] for i in raw_by_image),
        operating_counts={k:metrics[k]['S0']['per_class'][4] for k in MODELS},
        GT_changes={ref:dict(gain=[r['annotation_id'] for r in nod_rows if r['reference']==ref and r['transition']=='gain'],loss=[r['annotation_id'] for r in nod_rows if r['reference']==ref and r['transition']=='loss']) for ref in ['NB2_control','C2_control','C2_historical']}))
    # Bounded2x2 on the six unchanged NB2 sources: separate prediction/cap and refit.
    cells=[];decomp=[]
    for scope,ids in scopes.items():
        values={}
        for p in ['NB2_control','C3']:
            for th in ['NB2_control','C3']:
                mm=caches[p].metrics(hm[th],ids);values[(p,th)]=mm
                for k in SIX:cells.append(dict(scope=scope,predictions=p,thresholds=th,class_id=k,**mm['per_class'][k]))
        for k in SIX:
            p00=values[('NB2_control','NB2_control')]['per_class'][k];p10=values[('C3','NB2_control')]['per_class'][k]
            p01=values[('NB2_control','C3')]['per_class'][k];p11=values[('C3','C3')]['per_class'][k]
            for metric in ['TP','FP']:
                decomp.append(dict(scope=scope,class_id=k,label=LABELS[k],metric=metric,P0T0=p00[metric],P1T0=p10[metric],P0T1=p01[metric],P1T1=p11[metric],
                    prediction_at_T0=p10[metric]-p00[metric],threshold_at_P1=p11[metric]-p10[metric],
                    threshold_at_P0=p01[metric]-p00[metric],prediction_at_T1=p11[metric]-p01[metric],interaction=p11[metric]-p10[metric]-p01[metric]+p00[metric],total=p11[metric]-p00[metric]))
    write_csv(RF/'six_threshold_prediction_cells.csv',cells,list(cells[0]));write_csv(RF/'six_threshold_prediction_decomposition.csv',decomp,list(decomp[0]))
    identities=[]
    for iid in raw_by_image:
        for k in SIX:
            def keys(model,stage):
                tr=traces[model][iid]
                return {(tr['selected'][i]['source'],tr['selected'][i]['raw_index']) for i in tr[stage] if tr['selected'][i]['class_id']==k}
            n0,n1=keys('NB2_control','NMS'),keys('C3','NMS');a,b=keys('NB2_control','top500'),keys('C3','top500')
            identities.append(dict(image_id=iid,class_id=k,NMS_sets_equal=n0==n1,old_top500=len(a),C3_top500=len(b),lost_to_merge=len(a-b),gained_from_merge=len(b-a)))
    write_csv(RF/'six_box_merge_changes.csv',identities,list(identities[0]))

def main():
    lock=assert_locked()
    if lock['missing_raw']:
        print('INSUFFICIENT_CACHE',flush=True);return
    assert not (RF/'metrics.json').exists(),'analysis already exists; do not rerun to rescue'
    assert not torch.cuda.is_initialized()
    with session('cache_reconstruction_reference_refits_metrics_analysis') as check:
        try:
            coco=read_json(DATA/'coco/val.json');ims=sorted(coco['images'],key=lambda im:im['id']);ids=[im['id'] for im in ims]
            scopes=dict(S0=ids,S3=[i for i in ids if i not in [155,86]])
            folds=read_json(FOLDS)['folds'];old=read_json(NB/'metrics.json');anchors=old_thresholds(folds)
            originals=dict(C2_control=read_jsonl(C2/'predictions/predictions.jsonl'),NB2_detector=read_jsonl(NB/'predictions/NB2.jsonl'),NB2_control=read_jsonl(NB/'predictions/NB2-system.jsonl'))
            originals={k:{r['image_id']:core_record(r) for r in v} for k,v in originals.items()}
            original_traces={r['image_id']:r for r in read_jsonl(NB/'merge_trace.jsonl')}
            raw_by_image={};recs={k:[] for k in ['C2_control','NB2_control','NB2_detector']};traces={k:{} for k in MODELS};merge_times={k:[] for k in MODELS};counts=[]
            # Reproduce historical routes before creating C3 outputs or fitting new thresholds.
            for im in ims:
                check();iid=im['id'];raw={s:load_raw(s,iid,im) for s in RAW_DIRS};raw_by_image[iid]=raw
                for model in recs:
                    selected=select(raw,model);rec,tr=merge(iid,im,selected)
                    assert core_record(rec)==originals[model][iid],(model,iid,'record mismatch')
                    if model!='NB2_detector':traces[model][iid]=tr
                    recs[model].append(rec)
                oldtr=original_traces[iid];newtr=traces['NB2_control'][iid]
                assert [{k:p[k] for k in CORE_FIELDS} for p in oldtr['selected']]==[{k:p[k] for k in CORE_FIELDS} for p in newtr['selected']],(iid,'pre-cap trace mismatch')
                assert oldtr['NMS']==newtr['NMS'] and oldtr['cap2000']==newtr['cap2000'] and oldtr['top500']==newtr['top500']
                counts.append(dict(image_id=iid,**{s:len(r) for s,r in raw.items()},exact_records=True,exact_pre_cap_trace=True))
            reproduce(coco,recs,old,None,scopes,check)
            write_json(RF/'raw_validation.json',dict(status='PASS',images=counts,all40_reference_records_and_traces_exact=True,GPU_initialized=torch.cuda.is_initialized()))
            recs['C3']=[]
            for im in ims:
                iid=im['id'];raw=raw_by_image[iid]
                for model in MODELS:
                    st=time.perf_counter();rec,tr=merge(iid,im,select(raw,model));merge_times[model].append((time.perf_counter()-st)*1000)
                    if model=='C3':recs[model].append(rec);traces[model][iid]=tr
                    else:assert core_record(rec)==core_record(next(r for r in recs[model] if r['image_id']==iid))
                    save_trace(model,iid,tr)
                    assert all((p['source']=='B0' if p['class_id']==4 else p['source']=='NB2') for p in rec['predictions']) if model=='C3' else True
                check()
            for model in MODELS:jsonl(RF/f'predictions/{model}.jsonl',recs[model])
            caches={k:Cache(coco,recs[k]) for k in MODELS}
            b0_recs=read_jsonl(ROOT/'reports/full_train_lr_pilot_v1/validation/B0/predictions.jsonl');b0=Cache(coco,b0_recs)
            results={model:{} for model in MODELS}
            for name,fit,held in [('full',ids,[])]+[(f['name'],f['fit_ids'],f['held_ids']) for f in folds]:
                theta4=anchors['C2_historical'][name]['thresholds'][4]
                for model in MODELS:
                    check();out=RF/f'threshold_search/{model}_{name}'
                    results[model][name]=historical_search.search(coco,recs[model],caches[model],b0,fit,held,out,{4:theta4})
                    assert results[model][name]['thresholds'][4]==theta4 and results[model][name]['evaluations']<=21000
                    print('FIT',model,name,results[model][name]['evaluations'],flush=True)
            hm=maps_from_results(results,folds)
            assert all(hm[m][i][4]==old['thresholds']['C2_historical'][str(i)][4] for m in MODELS for i in ids)
            write_json(RF/'thresholds_by_fold.json',dict(at=now(),fixed_class4='C2 historical',folds=folds,
                systems={m:{f['name']:dict(thresholds=results[m][f['name']]['thresholds'],fit_ids=f['fit_ids'],held_ids=f['held_ids'],evaluations=results[m][f['name']]['evaluations']) for f in folds} for m in MODELS},
                held_image_thresholds=hm,full_legacy_only={m:results[m]['full']['thresholds'] for m in MODELS}))
            metrics={};aps={};pcs=[];comparison=[]
            for model in MODELS:
                metrics[model]={};aps[model]={}
                for scope,ss in scopes.items():
                    check();metrics[model][scope]=caches[model].metrics(hm[model],ss)
                    if model in ['C2_control','NB2_control']:
                        original='C2_historical' if model=='C2_control' else 'NB2_system'
                        aps[model][scope]=old['AP'][original][scope] # exact predictions and AP already reproduced above
                    else:
                        co,rr=subset(coco,recs[model],ss);aps[model][scope]=coco_metrics(co,validate_predictions(co,rr,500),500)
                    mm=metrics[model][scope];ap=aps[model][scope]
                    comparison.append(dict(model=model,scope=scope,**{k:mm[k] for k in ['TP','FP','FN','GT','recall','small_recall','precision','FP_per_image','macro_F1']},AP50=ap['AP50'],AP50_95=ap['AP50_95']))
                    pcs.extend(dict(model=model,scope=scope,class_id=k,**p,AP50=ap['per_class'][p['label']]['AP50'],AP50_95=ap['per_class'][p['label']]['AP50_95']) for k,p in enumerate(mm['per_class']))
                # Same prediction set as S0, only thresholds differ; AP unchanged for full diagnostic.
                metrics[model]['full40_refit_legacy_only']=caches[model].metrics(results[model]['full']['thresholds'])
            historical_names=dict(C2_historical='C2_historical',NB2_system_historical='NB2_system',NB2_detector_historical='NB2_detector')
            for name,original in historical_names.items():
                metrics[name]={s:old['metrics'][original][s] for s in scopes};aps[name]={s:old['AP'][original][s] for s in scopes}
                hm[name]={int(i):v for i,v in old['thresholds'][original].items()}
                source='C2_control' if name=='C2_historical' else 'NB2_control' if name=='NB2_system_historical' else 'NB2_detector'
                recs[name]=recs[source];caches[name]=Cache(coco,recs[name])
                for scope in scopes:
                    mm=metrics[name][scope];ap=aps[name][scope]
                    comparison.append(dict(model=name,scope=scope,**{k:mm[k] for k in ['TP','FP','FN','GT','recall','small_recall','precision','FP_per_image','macro_F1']},AP50=ap['AP50'],AP50_95=ap['AP50_95']))
                    pcs.extend(dict(model=name,scope=scope,class_id=k,**p,AP50=ap['per_class'][p['label']]['AP50'],AP50_95=ap['per_class'][p['label']]['AP50_95']) for k,p in enumerate(mm['per_class']))
            from scripts.c2_ft2_b0_routing_v1.common import THRESHOLDS
            bfixed=b0.metrics(THRESHOLDS);bhm=maps_from_results({'B0':anchors['B0']},folds)['B0'];bheld=b0.metrics(bhm);bfull=b0.metrics(anchors['B0']['full']['thresholds'])
            legacy={m:dict(full_vs_deployed=gate(metrics[m]['full40_refit_legacy_only'],bfixed,aps[m]['S0']['AP50_95'],old['AP']['B0']['S0']['AP50_95']),
                full_vs_B0_refit=gate(metrics[m]['full40_refit_legacy_only'],bfull,aps[m]['S0']['AP50_95'],old['AP']['B0']['S0']['AP50_95'],True),
                held_vs_deployed=gate(metrics[m]['S0'],bfixed,aps[m]['S0']['AP50_95'],old['AP']['B0']['S0']['AP50_95']),
                held_vs_B0_refit=gate(metrics[m]['S0'],bheld,aps[m]['S0']['AP50_95'],old['AP']['B0']['S0']['AP50_95'],True)) for m in MODELS}
            write_csv(RF/'per_class_metrics.csv',pcs,list(pcs[0]));write_csv(RF/'comparison.csv',comparison,list(comparison[0]))
            write_json(RF/'metrics.json',dict(at=now(),status='COMPLETE',metrics=metrics,AP=aps,primary='S0 merged-held; historical metrics kept separate,never replaced by controls',
                S3='remove155/86 from held,no refit,not independent',AP_source='pre-operating-threshold top500',legacy_gates=legacy,full40='legacy diagnostic only,not used for decisions'))
            decision=decide(metrics,aps);write_json(RF/'decision.json',decision)
            analyze(coco,recs,caches,hm,metrics,aps,traces,raw_by_image,scopes,folds)
            from .tiny import tiny_ap,operating_tiny
            tiny_rows=[];tiny_aps={};alias=dict(C2_historical='C2_control',NB2_system_historical='NB2_control',NB2_detector_historical='NB2_detector')
            for model in MODELS+list(historical_names):
                for scope,ss in scopes.items():
                    check();key=(alias.get(model,model),scope)
                    if key not in tiny_aps:
                        co,rr=subset(coco,recs[model],ss);tiny_aps[key]=tiny_ap(co,rr)
                    diag=operating_tiny(caches[model],hm[model],ss)
                    assert tiny_aps[key]['GT']==diag['GT'],('tiny GT definition mismatch',model,scope)
                    tiny_rows.append(dict(model=model,scope=scope,**diag,AP50=tiny_aps[key]['AP50'],AP50_95=tiny_aps[key]['AP50_95']))
            write_csv(RF/'tiny_metrics.csv',tiny_rows,list(tiny_rows[0]))
            write_json(RF/'tiny_metrics.json',dict(at=now(),status='COMPLETE',rows=tiny_rows,definition=read_json(CF/'protocol.json')['metrics'],used_for_threshold_or_decision=False))
            write_json(RF/'latency.json',dict(at=now(),C3_system_latency='NOT_MEASURED',GPU_seconds=0,
                historical_NB2_system_median_ms=read_json(NB/'latency.json')['NB2_system_ms']['p50'],historical_timing_is_not_C3_measurement=True,
                CPU_route_merge_ms={k:dict(p50=float(np.median(v)),p95=float(np.percentile(v,95)),mean=float(np.mean(v)),n=len(v)) for k,v in merge_times.items()},
                CPU_definition='single measurement per image/config of route+CPU tensor/NMS/cap/top500; raw decoding and GPU detector passes excluded; not full-system latency'))
            assert not torch.cuda.is_initialized();protected_check();check()
            write_json(RF/'execution_summary.json',dict(at=now(),status='COMPLETE',GPU_seconds=0,checkpoints_loaded=False,inference_runs=0,train_runs=0,new_routings=1,
                decision=decision['status'],CUDA_initialized=False,torch_threads=4,raw_cache_count=120,source_models_per_system=2))
            print('DONE',decision['status'],flush=True)
        except BaseException as ex:
            import traceback
            write_json(RF/'technical_failure.json',dict(at=now(),status='TECHNICAL_FAILURE',error=repr(ex),traceback=traceback.format_exc()))
            if not (RF/'decision.json').exists():write_json(RF/'decision.json',dict(at=now(),status='TECHNICAL_FAILURE',error=repr(ex),quality_verdict=None))
            raise

if __name__=='__main__':main()
