"""Fixed paired selection, confirmation and inferred-group bootstrap."""
import argparse
from collections import defaultdict
import numpy as np
from .common import *

def metrics(arm,seed):return read_json(REPORT/'evaluations'/f'skin_multicondition_v3_{arm}_s{seed}_B_full'/'metrics.json')

def compare42():
    if (REPORT/'seed42_decision.json').exists():return read_json(REPORT/'seed42_decision.json')
    c,a=metrics('C0',42),metrics('A1',42)
    gain=a['point']['group_recall']['acne']-c['point']['group_recall']['acne'] if a['point'] and c['point'] else None
    chosen='A1' if a['passes'] and gain is not None and gain>=.01 else 'C0' if c['passes'] else None
    result=dict(at=now(),status='COMPLETE',selected_arm=chosen,confirmation_enabled=chosen is not None,A1_minus_C0_acne=gain,A1_data_value_gate=gain is not None and gain>=.01,C0_passes=c['passes'],A1_passes=a['passes'],reason='Fixed gates applied; A1 requires added data value; C0 may qualify without ACNE04 benefit',selected_seed=42,no_seed_substitution=True)
    write_json(REPORT/'seed42_decision.json',result)
    task(13,'DONE','seed42_decision.json; evaluations/: fixed paired gates and per-class/size/error analysis')
    return result

def bootstrap(a,b):
    mapping={r['image_id']:r['group_id'] for r in read_jsonl(DATA/'manifest.jsonl') if r['split']=='val'}
    ids=sorted({r['image_id'] for r in a['gt_rows']});groups=sorted(set(mapping.get(i,i) for i in ids),key=str)
    def counts(m):
        out=np.zeros((len(groups),10,2));lookup={g:i for i,g in enumerate(groups)}
        for r in m['gt_rows']:
            index=lookup[mapping.get(r['image_id'],r['image_id'])];ks=[r['cls'],8]+([9] if r['size']=='lt8px' else [])
            for k in ks:out[index,k,1]+=1;out[index,k,0]+=r['kind']=='TP'
        return out
    aa,bb=counts(a),counts(b);rng=np.random.default_rng(2026);deltas=[]
    for _ in range(2000):
        ix=rng.integers(0,len(groups),len(groups));x=aa[ix].sum(0);y=bb[ix].sum(0)
        rx=np.divide(x[:,0],x[:,1],out=np.full(10,np.nan),where=x[:,1]>0);ry=np.divide(y[:,0],y[:,1],out=np.full(10,np.nan),where=y[:,1]>0)
        deltas.append([ry[8]-rx[8],ry[9]-rx[9],np.nanmean(ry[:5])-np.nanmean(rx[:5])])
    arr=np.array(deltas)
    return dict(unit='inferred source group; not verified patient',groups=len(groups),replicates=2000,seed=2026,CI95={n:np.nanpercentile(arr[:,i],[2.5,97.5]).tolist() for i,n in enumerate(['micro_recall_delta','small_recall_delta','macro_acne_delta'])},limitation='Same validation used for model/threshold selection; intervals do not correct selection optimism; never lesions as independent samples')

def finalize_selection():
    if (REPORT/'selection.json').exists():return read_json(REPORT/'selection.json')
    d=read_json(REPORT/'seed42_decision.json');rows=[];available={}
    for seed in [42,43,44]:
        for arm in ['C0','A1']:
            p=REPORT/'evaluations'/f'skin_multicondition_v3_{arm}_s{seed}_B_full'/'metrics.json'
            if not p.exists():continue
            m=read_json(p);available[(arm,seed)]=m;q=m['point']
            rows.append(dict(arm=arm,seed=seed,passes=m['passes'],micro_recall=q['micro_recall'] if q else None,acne_recall=q['group_recall']['acne'] if q else None,small_recall=m.get('size',{}).get('lt8px',{}).get('recall'),precision=q['precision'] if q else None,FP_per_image=q['FP_per_image'] if q else None,AP500=m['dense']['AP50_95'],macro_F1=q['macro_F1'] if q else None))
    write_csv(REPORT/'seed_confirmation.csv',rows,list(rows[0]))
    arm=d['selected_arm'];complete=len(available)==6;deltas=[]
    for seed in [42,43,44]:
        a=available.get(('A1',seed));c=available.get(('C0',seed))
        if a and c and a['point'] and c['point']:deltas.append(a['point']['group_recall']['acne']-c['point']['group_recall']['acne'])
    data_stable=complete and len(deltas)==3 and float(np.mean(deltas))>=.01 and sum(v>0 for v in deltas)>=2
    stable=bool(arm) and complete and sum(available[(arm,s)]['passes'] for s in [42,43,44])>=2 and available[(arm,42)]['passes'] and (data_stable if arm=='A1' else True)
    quality='IMPROVED_ON_VAL' if stable else 'INCONCLUSIVE' if arm else 'NOT_IMPROVED'
    base=read_json(REPORT/'baseline.json');selected=available[(arm,42)] if stable else base['deployed']
    cis={}
    for name in ['C0','A1']:
        m=available[(name,42)]
        if m['point']:cis[f'{name}_vs_B0_recal']=bootstrap(base['recalibrated'],m)
    if available[('C0',42)]['point'] and available[('A1',42)]['point']:cis['A1_vs_C0']=bootstrap(available[('C0',42)],available[('A1',42)])
    write_json(REPORT/'paired_bootstrap.json',cis)
    result=dict(at=now(),status='FROZEN_BEFORE_ROBUSTNESS',quality_outcome=quality,selected_arm=arm if stable else 'B0',selected_seed=42 if stable else None,confirmation_complete=complete,stable=stable,ACNE04_stable_data_value=data_stable,A1_C0_acne_deltas=deltas,A1_C0_mean=float(np.mean(deltas)) if deltas else None,A1_C0_std=float(np.std(deltas,ddof=1)) if len(deltas)>1 else None,
        weights=selected.get('weights',str(WEIGHTS)),weights_sha256=selected.get('weights_sha256',sha(WEIGHTS)),thresholds=selected['point']['thresholds'],profile=read_json(CONFIG/'protocol.json')['validation_profile'],metrics=selected,predictions=selected.get('predictions',base['predictions']),active_serving_changed=False,test_tuning=False)
    write_json(REPORT/'selection.json',result)
    write_json(REPORT/'decision.json',dict(at=result['at'],quality_outcome=quality,selected_arm=result['selected_arm'],seed42=d,confirmation_complete=complete,stable=stable,ACNE04_stable_data_value=data_stable,selection_sha256=sha(REPORT/'selection.json')))
    base_rows=[]
    for name,m in [('B0_deployed',base['deployed']),('B0_recalibrated',base['recalibrated'])]:
        q=m['point'];base_rows.append(dict(arm=name,seed='',passes='',micro_recall=q['micro_recall'],acne_recall=q['group_recall']['acne'],small_recall=m['size']['lt8px']['recall'],precision=q['precision'],FP_per_image=q['FP_per_image'],AP500=m['dense']['AP50_95'],macro_F1=q['macro_F1']))
    write_csv(REPORT/'comparison.csv',base_rows+rows,list(rows[0]))
    lines=['# V3 error analysis','', 'The operating point is calibrated on validation only under both precision and FP constraints. Total FN and completely missed are distinct. Source-fixed1280 size bins are used for every arm.','']
    for name,m in [('B0 recalibrated',base['recalibrated']),('C0 seed42',available[('C0',42)]),('A1 seed42',available[('A1',42)])]:
        lines += [f'## {name}', '',f"FN={m.get('FN')}; completely missed={m.get('completely_missed')}; GT error taxonomy={m.get('GT_errors')}; FP taxonomy={m.get('FP_errors')}.", '']
    lines += ['Per-class, per-size, PR/FROC sampled operating curve, threshold-independent AP, kept-box localization recall and proposal coverage at floor0.001: corresponding evaluations/*/metrics.json and baseline.json. Proposal coverage is not an absolute model ceiling.', '', 'Paired bootstrap uses2000 resamples of inferred source groups, not individual lesions. Selection optimism remains because this validation set selects both checkpoints and thresholds. Historical test is not opened for tuning.']
    (REPORT/'error_analysis.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    if not d['confirmation_enabled']:task(14,'SKIPPED_WITH_REASON','seed42_decision.json: no qualifying seed42 signal; no seed search')
    elif complete:task(14,'DONE','seed_confirmation.csv; paired_bootstrap.json; selection.json')
    else:task(14,'DEFERRED','Insufficient V3 budget or incomplete confirmation; stability INCONCLUSIVE; B0 retained')
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--final',action='store_true');a=p.parse_args();print(finalize_selection() ['quality_outcome'] if a.final else compare42())
