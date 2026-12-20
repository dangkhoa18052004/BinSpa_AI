"""Paired comparison, conditional confirmation, held-group sensitivity and uncertainty."""
from collections import Counter
import copy
import numpy as np
from .common import *
from .cache import Cache,metric_counts,filtered
from .gates import gate
from .search import search
from scripts.skin_multicondition_v1.recall_recovery import capped,operating
from scripts.skin_multicondition_v1.error_analysis import classify_errors

def chosen(arm,seed):
    p=RUNS/f'{arm}_s{seed}_full';m=read_json(p/'run_manifest.json');assert m['status']=='COMPLETE'
    s=read_json(p/'checkpoint_selection.json');r=copy.deepcopy(s.get('best_eligible',s['best_diagnostic']))
    r.update(arm=arm,seed=seed,run=str(p),eligible='best_eligible' in s)
    return r

def compare42():
    b=read_json(REPORT/'baseline.json');coco=read_json(DATA/'coco/val.json');bc=Cache(coco,capped(read_jsonl(b['predictions']),500));base_ids=bc.matched_ids(THRESHOLDS)
    models=[('B0',b['metrics'],b['AP500'],None)];per=[];errors=[];decisions={}
    for arm in ['R0','R1']:
        r=chosen(arm,42);decisions[arm]=r;records=read_jsonl(r['predictions']);cache=Cache(coco,records);tp=cache.matched_ids(r['thresholds'])
        gt,fp=classify_errors(coco,records,r['thresholds']);reference=operating(coco,records,r['thresholds'])
        assert reference['counts']['TP']==r['fit_metrics']['TP'] and reference['counts']['FP']==r['fit_metrics']['FP']
        write_json(REPORT/f'{arm}_error_details.json',dict(retained_GT=sorted(base_ids&tp),new_GT=sorted(tp-base_ids),lost_GT=sorted(base_ids-tp),GT_errors=gt,FP_errors=fp))
        errors.append(dict(arm=arm,retained=len(base_ids&tp),new=len(tp-base_ids),lost=len(base_ids-tp),GT_taxonomy=dict(Counter(g['kind'] for g in gt)),FP_taxonomy=dict(Counter(f['kind'] for f in fp))))
        models.append((arm,r['fit_metrics'],r['AP500'],r))
    rows=[]
    for name,m,ap,r in models:
        rows.append(dict(model=name,seed=42 if r else None,epoch=r['epoch'] if r else None,**{k:m[k] for k in ['TP','FP','FN','recall','small_recall','precision','FP_per_image','macro_recall','macro_acne_recall','macro_F1']},AP500=ap,eligible=r['eligible'] if r else False,J=r['J'] if r else 0,failed=';'.join(r['gate']['failed']) if r else 'baseline reference'))
        per.extend(dict(model=name,**row) for row in m['per_class'])
    write_csv(REPORT/'comparison.csv',rows,list(rows[0]));write_csv(REPORT/'per_class.csv',per,list(per[0]))
    text=['# Phân tích cặp seed42','', 'Cùng B0 tám lớp, cùng mẫu và số bước. R0 đo train thêm và policy chọn checkpoint; R1−R0 mới là so sánh cơ chế KD.']
    for e in errors:text+=['',f"{e['arm']}: giữ {e['retained']} GT từng nhận đúng bởi B0, thêm {e['new']}, mất {e['lost']}. GT errors: {e['GT_taxonomy']}. FP: {e['FP_taxonomy']}."]
    text+=['','C0/A1 chỉ tham khảo V3: đã qua warmup một lớp, không phải đối chứng tương đương R0. Số liệu và kết luận cũ giữ trong reports/skin_multicondition_v3/comparison.csv và reports/skin_multicondition_v3_1/FINAL_REPORT.md.','Chọn checkpoint/ngưỡng trên cùng val có selection optimism. Không suy ra quên lớp hoặc lợi ích KD chỉ từ một seed.']
    (REPORT/'error_analysis.md').write_text('\n'.join(text)+'\n',encoding='utf8')
    signal=any(r['eligible'] for r in decisions.values())
    needed=sum(read_json(RUNS/f'{arm}_s42_full/run_manifest.json')['session_seconds'] for arm in ['R0','R1'])*2*1.25+900
    enable=signal and 43200-budget_used()>needed
    result=dict(at=now(),arms=decisions,seed42_signal=signal,confirmation_enabled=enable,confirmation_projected_seconds=needed,remaining_GPU_seconds=43200-budget_used(),reason='Eligible seed42 and sufficient paired budget' if enable else 'Neither seed42 arm passes all quality gates' if not signal else 'Seed42 signal, insufficient budget for all4 confirmation runs',baseline_unchanged=True)
    write_json(REPORT/'seed42_decision.json',result);task(11,'DONE','comparison.csv; per_class.csv; error_analysis.md; seed42_decision.json')
    if not enable:task(12,'SKIPPED_WITH_REASON',result['reason'])
    return result

def mean_metrics(metrics):
    out=copy.deepcopy(metrics[0])
    for k,v in out.items():
        if isinstance(v,(int,float)):out[k]=float(np.mean([m[k] for m in metrics]))
    for k in range(8):
        for field,v in out['per_class'][k].items():
            if isinstance(v,(int,float)):out['per_class'][k][field]=float(np.mean([m['per_class'][k][field] for m in metrics]))
    return out

def bootstrap(caches,thresholds,coco,out):
    folds=read_json(ROOT/'reports/skin_multicondition_v3_1/fold_manifest.json')['folds'];rng=np.random.default_rng(2026)
    stats={n:[] for n in caches};count={n:np.stack([c.counts(thresholds[n],f['held_ids']) for f in folds]) for n,c in caches.items()}
    first=next(iter(caches.values()));gt=np.stack([first.denominators(f['held_ids'])[0] for f in folds]);sz=np.stack([first.denominators(f['held_ids'])[1] for f in folds]);ns=np.array([len(f['held_ids']) for f in folds])
    for _ in range(2000):
        ix=rng.integers(0,8,8)
        for name in caches:
            m=metric_counts(count[name][ix].sum(0),gt[ix].sum(0),sz[ix].sum(0),int(ns[ix].sum()));stats[name].append([m['recall'],m['small_recall'],m['precision'],m['FP_per_image'],*[m['per_class'][k]['recall'] for k in PROTECTED]])
    names=['recall','small_recall','precision','FP_per_image','nodule_recall','atrophic_scar_recall','hypertrophic_scar_recall'];result={}
    pairs=[(n,'B0') for n in caches if n!='B0']+([('R1','R0')] if 'R0' in caches and 'R1' in caches else [])
    for a,b in pairs:
        delta=np.array(stats[a],dtype=float)-np.array(stats[b],dtype=float);result[a+'-'+b]={}
        for i,name in enumerate(names):
            v=delta[:,i];v=v[np.isfinite(v)];result[a+'-'+b][name]=dict(CI95=np.quantile(v,[.025,.975]).tolist() if len(v) else None,valid_replicates=len(v))
    write_json(out,dict(at=now(),repeats=2000,seed=2026,unit='8 inferred groups, not verified patients',selection_optimism=True,results=result))

def select():
    task(13,'IN_PROGRESS','Fixed checkpoint choices; paired bootstrap and conditional held-group threshold fits')
    b=read_json(REPORT/'baseline.json');decision=read_json(REPORT/'seed42_decision.json');coco=read_json(DATA/'coco/val.json');brecords=capped(read_jsonl(b['predictions']),500);bc=Cache(coco,brecords)
    seeds=[42,43,44] if decision['confirmation_enabled'] else [42];runs={a:[chosen(a,s) for s in seeds] for a in ['R0','R1']};stable={};confirmation=[]
    for a,rs in runs.items():
        mean=mean_metrics([r['fit_metrics'] for r in rs]);mg=gate(mean,b['metrics'],float(np.mean([r['AP500'] for r in rs])),b['AP500'])
        stable[a]=len(seeds)==3 and rs[0]['eligible'] and sum(r['eligible'] for r in rs)>=2 and mg['passes']
        for r in rs:confirmation.append(dict(arm=a,seed=r['seed'],epoch=r['epoch'],eligible=r['eligible'],recall=r['fit_metrics']['recall'],small_recall=r['fit_metrics']['small_recall'],precision=r['fit_metrics']['precision'],FP_per_image=r['fit_metrics']['FP_per_image'],protected_macro_recall=float(np.mean([r['fit_metrics']['per_class'][k]['recall'] for k in PROTECTED]))))
        write_json(REPORT/f'{a}_seed_mean.json',dict(seeds=seeds,metrics=mean,gate=mg,stable=stable[a]))
    write_csv(REPORT/'seed_confirmation.csv',confirmation,list(confirmation[0]))
    deltas=[]
    for r0,r1 in zip(runs['R0'],runs['R1']):
        x,y=r0['fit_metrics'],r1['fit_metrics'];d={k:y[k]-x[k] for k in ['recall','small_recall','precision','FP_per_image']};d['protected_macro_recall']=float(np.mean([y['per_class'][k]['recall']-x['per_class'][k]['recall'] for k in PROTECTED]));d['seed']=r0['seed'];deltas.append(d)
    means={k:float(np.mean([d[k] for d in deltas])) for k in deltas[0] if k!='seed'}
    benefit=any(means[k]>=floor and sum(d[k]>0 for d in deltas)>=2 for k,floor in [('recall',.01),('small_recall',.01),('protected_macro_recall',.02)])
    no_protected_violation=all(not any(('nodule' in f or 'scar' in f) for f in r['gate']['failed']) for r in runs['R1'])
    kd_stable=len(seeds)==3 and benefit and means['precision']>=0 and means['FP_per_image']<=0 and no_protected_violation
    write_json(REPORT/'KD_value.json',dict(seeds=seeds,deltas=deltas,mean=means,stable_KD_benefit=kd_stable,causal_scope='paired recipe and selection policy only, development validation'))
    candidate='R1' if stable['R1'] and (not stable['R0'] or kd_stable) else 'R0' if stable['R0'] else None
    provisional=candidate or ('R0' if runs['R0'][0]['eligible'] else 'R1' if runs['R1'][0]['eligible'] else None)
    caches={'B0':bc,**{a:Cache(coco,read_jsonl(rs[0]['predictions'])) for a,rs in runs.items()}};thresholds={'B0':THRESHOLDS,**{a:rs[0]['thresholds'] for a,rs in runs.items()}}
    bootstrap(caches,thresholds,coco,REPORT/'paired_bootstrap.json')
    held_checks=None;new_checks=None;crossfit_status='SKIPPED_WITH_REASON: no seed42 checkpoint passed full quality gate'
    if provisional:
        arm=provisional;r=runs[arm][0];bnew=read_json(REPORT/'B0_new/result.json');new_checks=gate(r['fit_metrics'],bnew['fit_metrics'],r['AP500'],b['AP500'],new_weights=True)
        maps={arm:{},'B0_new':{}};folds=read_json(ROOT/'reports/skin_multicondition_v3_1/fold_manifest.json')['folds'];unsupported=[]
        for f in folds:
            for name,records in [(arm,read_jsonl(r['predictions'])),('B0_new',brecords)]:
                fit=search(coco,records,bc,REPORT/'group_crossfit'/f"{name}_{f['name']}",f['fit_ids'],f['held_ids']);maps[name].update({iid:fit['thresholds'] for iid in f['held_ids']})
                unsupported.extend(k for k in fit['unsupported_classes'] if k in PROTECTED)
        held=caches[arm].metrics(maps[arm]);baseheld=bc.metrics(maps['B0_new'])
        held_checks=dict(vs_deployed=gate(held,b['metrics'],r['AP500'],b['AP500']),vs_B0_new=gate(held,baseheld,r['AP500'],b['AP500'],new_weights=True),unsupported_protected=unsupported,metrics=held,B0_new_metrics=baseheld)
        passed=held_checks['vs_deployed']['passes'] and held_checks['vs_B0_new']['passes'] and not unsupported and new_checks['passes']
        if not passed:candidate=None
        write_json(REPORT/'group_crossfit/aggregate.json',held_checks)
        bootstrap({'B0':bc,arm:caches[arm]},{'B0':maps['B0_new'],arm:maps[arm]},coco,REPORT/'group_crossfit/paired_bootstrap.json')
        crossfit_status='PASS' if passed else 'INCONCLUSIVE'
    outcome='IMPROVED_RESEARCH' if candidate else 'INCONCLUSIVE' if provisional else 'NOT_IMPROVED'
    result=dict(at=now(),quality_outcome=outcome,candidate_arm=candidate,selected_arm=candidate or 'B0',seed=42,stable=stable,stable_KD_benefit=kd_stable,confirmation_seeds=seeds,crossfit_status=crossfit_status,held_checks=held_checks,vs_B0_new=new_checks,candidate=runs[candidate][0] if candidate else None,weights=runs[candidate][0]['checkpoint'] if candidate else str(WEIGHTS),weights_sha256=sha(runs[candidate][0]['checkpoint'] if candidate else WEIGHTS),thresholds=runs[candidate][0]['thresholds'] if candidate else THRESHOLDS,active_serving_changed=False,test_used=False,selection_optimism=True)
    write_json(REPORT/'selection.json',result);task(13,'DONE','selection.json; paired_bootstrap.json; '+crossfit_status)
    if not candidate:task(14,'SKIPPED_WITH_REASON','No qualified new candidate; retain B0, no deployment/runtime change')
    if len(seeds)==3:task(12,'DONE','Four full paired confirmation runs; seed_confirmation.csv; seed mean gates')
    return result

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('action',choices=['compare42','select']);a=p.parse_args();globals()[a.action]()
