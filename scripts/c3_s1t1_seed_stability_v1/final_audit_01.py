"""Read-only verification of committed training exposure and final three-seed reports.

No new search, checkpoint load, inference, data change, criterion or decision change.
"""
import csv
import math
import statistics
from collections import Counter
from .continuation_common import *

def rows(name):
    with (RF/name).open(encoding='utf8',newline='') as f:return list(csv.DictReader(f))

def main():
    out=RF/'final_audit_01';assert not out.exists();out.mkdir()
    assert read_json(RF/'recovery_driver_01.json')['status']=='COMPLETE'
    required=['FINAL_REPORT.md','NEXT_ACTION.md','MODEL_CARD.md','RUNBOOK.md','protocol_lock.json','seed_wiring_checks.json','training_checks.json',
        'run_summary.csv','metrics_by_seed.csv','per_class_stability.csv','gate_status_by_seed.csv','GT_seed_stability.csv','decision.json','evidence_inventory.json']
    assert all((RF/name).is_file() for name in required)
    t=time.perf_counter();ct=time.process_time();exposure=[];training={}
    for s in [43,44]:
        pool={r['id']:r for r in read_jsonl(CF/f'seed{s}/pool_manifest.jsonl')}
        order=read_jsonl(CF/f'seed{s}/sample_order.jsonl');summary=read_json(RF/f'seed{s}/training_summary.json')
        assert summary['status']=='COMPLETE' and summary['completed_epochs']==60 and summary['calls']==5700 and summary['position']==45600
        expected=Counter();observed=Counter();seen={};first_lr=None;executions=0
        for session in summary['sessions']:
            with (ROOT/session['log']).open(encoding='utf8') as f:
                for line in f:
                    r=json.loads(line);executions+=1
                    assert r['calls'] not in seen,'unexpected rollback/replay needs explicit committed-branch handling'
                    seen[r['calls']]=r['position']
                    assert r['position']==8*r['calls'] and r['order']==order[r['position']-8:r['position']]
                    assert len(r['order'])==len(r['exposure'])==len(r['augmentation'])==8
                    assert math.isfinite(r['loss']) and all(math.isfinite(v) for v in r['components'].values())
                    assert r['EMA_updates']==r['calls']==r['successful']+r['AMP_skips']
                    assert r['skipped']==(r['grad_norm'] is None)
                    if r['grad_norm'] is not None:assert math.isfinite(r['grad_norm'])
                    if first_lr is None:first_lr=r['lr']
                    assert r['lr']==first_lr,'constant recipe LR changed'
                    for o,e,a in zip(r['order'],r['exposure'],r['augmentation']):
                        pp=pool[o['view_id']];ids=[x['annotation_id'] for x in pp['annotations']];classes=[x['class_id'] for x in pp['annotations']]
                        assert e['annotation_ids']==ids and e['classes']==classes
                        if pp['kind']=='tile':assert a['affine']=='none'
                        for aid,k in zip(ids,classes):
                            expected[k]+=1;observed[k]+=1
                    assert abs(sum(r['components'].values())-r['loss'])<=1e-4
        assert set(seen)==set(range(1,5701)) and executions==5700
        for k in range(8):exposure.append(dict(seed=s,class_id=k,label=LABELS[k],GT_exposures=observed[k]))
        training[s]=dict(status='PASS',calls=5700,inputs=45600,logged_annotation_IDs_classes_exact=True,constant_LR=True,finite_loss=True,
            canonical_labels=True,context_affine_disabled=True,EMA_and_AMP_counters_exact=True,optimizer_successful=summary['successful_updates'],AMP_skips=summary['AMP_skips'])
    write_csv(out/'verified_training_exposure.csv',exposure,list(exposure[0]))
    mm=read_json(RF/'metrics.json');dec=read_json(RF/'decision.json');th=read_json(RF/'thresholds_by_seed.json')
    folds=th['folds'];held=[i for f in folds for i in f['held_ids']]
    assert len(held)==len(set(held))==40
    for f in folds:assert len(f['fit_ids'])==35 and len(f['held_ids'])==5 and not set(f['fit_ids'])&set(f['held_ids'])
    for s in ['2026','43','44']:
        for f in folds:
            anchor=read_json(ROOT/f'reports/c2_ft2_b0_routing_v1/threshold_search/C2_{f["name"]}/result.json')['thresholds'][4]
            assert th['results'][s][f['name']]['thresholds'][4]==anchor
        m=mm['metrics'][s]['VAL40'];assert m['TP']+m['FN']==m['GT']==4491
        assert sum(p['TP'] for p in m['per_class'])==m['TP'] and sum(p['FP'] for p in m['per_class'])==m['FP']
    gt=rows('GT_seed_stability.csv');assert len(gt)==4491 and len({r['annotation_id'] for r in gt})==4491
    for s in ['2026','43','44']:
        matched=[r for r in gt if r[f'TP_seed{s}']=='True']
        assert len(matched)==mm['metrics'][s]['VAL40']['TP']
        for k in range(8):assert sum(int(r['class_id'])==k for r in matched)==mm['metrics'][s]['VAL40']['per_class'][k]['TP']
    assert all(sum(r[f'TP_seed{s}']=='True' for s in ['2026','43','44'])==int(r['TP_seed_count']) for r in gt)
    metricrows=rows('metrics_by_seed.csv')
    for r in rows('aggregate_stability.csv'):
        vals=[float(x[r['metric']]) for x in metricrows if x['scope']==r['scope']]
        assert len(vals)==3
        for key,value in [('mean',statistics.mean(vals)),('sample_SD',statistics.stdev(vals)),('minimum',min(vals)),('maximum',max(vals))]:
            assert math.isclose(float(r[key]),value,abs_tol=1e-12,rel_tol=1e-12),(r['metric'],key)
    allagg=all(j['aggregate_pass'] for seed in dec['judgments'].values() for j in seed.values())
    pattern={s:{b:j['class_guards'] for b,j in dec['judgments'][s].items()} for s in ['2026','43','44']}
    expected_status='SEED_SENSITIVE' if not allagg else 'STABLE_AGGREGATE_GAIN_WITH_CLASS_TRADEOFF' if len({digest(p) for p in pattern.values()})==1 else 'STABLE_AGGREGATE_GAIN_WITH_VARIABLE_CLASS_GUARDS'
    assert dec['status']==expected_status and dec['preserves_seed2026_status']=='INFERENCE_GAIN_BUT_SYSTEM_TRADEOFF'
    old=read_json(OLD/'metrics.json');assert mm['metrics']['2026']==old['metrics']['C3']['S1T1'] and mm['AP']['2026']==old['AP']['C3']['S1']
    assert mm['baseline_metrics']['C2_historical']==old['historical']['C2_historical'] and mm['baseline_metrics']['C2_S1T1']==old['metrics']['C2']['S1T1']
    inventory=read_json(RF/'evidence_inventory.json')
    for path,row in inventory['files'].items():assert sha(ROOT/path)==row['sha256'] and (ROOT/path).stat().st_size==row['bytes'],path
    assert used_gpu()<=43200
    result=dict(at=now(),status='PASS',required_files=len(required),training=training,GT_rows=4491,
        three_seed_aggregate_statistics_recomputed=True,decision_recomputed=expected_status,
        fold_splits_and_nodule_thresholds_exact=True,baseline_and_seed2026_reuse_exact=True,
        inventory_files_verified=len(inventory['files']),protected=protected_check(),storage=storage(),
        GPU_phase_wall_seconds=used_gpu(),CPU_audit_wall_seconds=time.perf_counter()-t,CPU_audit_process_seconds=time.process_time()-ct)
    write_json(out/'audit.json',result)
    print('FINAL_AUDIT_PASS',expected_status,'files',len(inventory['files']),flush=True)

if __name__=='__main__':main()
