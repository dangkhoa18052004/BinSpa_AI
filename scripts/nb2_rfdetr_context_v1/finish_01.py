"""Read-only numerical/exposure audit and final evidence inventory after scoring."""
from collections import Counter
import subprocess
import numpy as np
import torch
from .common import *
from .main_01 import used_before_main

OUT=RF/'continuation_01';RUN=UF/'continuation_01'

def main():
    assert read_json(OUT/'training_summary.json')['status']=='COMPLETE'
    assert read_json(OUT/'metrics.json')['status']=='COMPLETE'
    assert read_json(OUT/'latency.json')['status']=='MEASURED'
    assert read_json(OUT/'visual_review.json')['directly_viewed']
    t=time.perf_counter();ct=time.process_time()
    order=read_jsonl(CF/'sample_order.jsonl');pool={r['id']:r for r in read_jsonl(CF/'pool_manifest.jsonl')}
    actual=[];classes=Counter();parents=Counter();gts=Counter();calls=success=skips=0;finite_losses=True;maxgrad=0
    for line in (RUN/'train/steps.jsonl').open(encoding='utf8'):
        r=json.loads(line);calls+=1;success+=not r['skipped'];skips+=r['skipped']
        assert r['calls']==calls and r['position']==calls*8 and r['EMA_updates']==calls
        assert r['successful']==success and r['AMP_skips']==skips
        finite_losses &= np.isfinite(r['loss']) and all(np.isfinite(v) for v in r['components'].values())
        if not r['skipped']:assert r['grad_norm'] is not None and np.isfinite(r['grad_norm']);maxgrad=max(maxgrad,r['grad_norm'])
        for o,exp,aug in zip(r['order'],r['exposure'],r['augmentation']):
            actual.append(o);parents[(o['epoch'],o['parent_id'])]+=1
            row=pool[o['view_id']]
            assert exp['annotation_ids']==[a['annotation_id'] for a in row['annotations']]
            assert exp['classes']==[a['class_id'] for a in row['annotations']]
            if row['kind']=='tile':assert aug['affine']=='none'
            classes.update(exp['classes']);gts.update(exp['annotation_ids'])
    assert calls==5700 and actual==order and set(parents.values())=={4} and len(parents)==190*60 and finite_losses
    expected={int(k):v for k,v in read_json(RF/'data_audit.json')['class_exposure'].items()}
    assert dict(classes)==expected
    last=torch.load(RUN/'train/last.pt',map_location='cpu',weights_only=False)
    final=torch.load(RUN/'train/final_EMA.pt',map_location='cpu',weights_only=False)
    assert last['position']==45600 and last['calls']==last['ema_updates']==5700
    assert final['epoch']==60 and final['weights_kind']=='EMA'
    assert all(torch.equal(v,last['ema'][k]) for k,v in final['model'].items())
    exposure=dict(at=now(),status='PASS',actual_inputs=len(actual),actual_order_equals_locked=True,parents=190,epochs=60,
        optimizer_calls=calls,successful_updates=success,AMP_skips=skips,EMA_updates=calls,finite_losses=True,
        max_successful_grad_norm=maxgrad,class_exposure=dict(classes),unique_GT_exposed=len(gts),
        EMA60_export_equals_last_EMA=True,CPU_wall_seconds=time.perf_counter()-t,CPU_process_seconds=time.process_time()-ct)
    write_json(OUT/'actual_exposure_audit.json',exposure)
    train=read_json(OUT/'training_summary.json');lat=read_json(OUT/'latency.json')
    gpu=used_before_main()+train['total_main_seconds']+lat['GPU_session_seconds']
    cpu_known=read_json(RF/'cpu_sessions.json')[0]['wall_seconds']+read_json(OUT/'search_QA/checks.json')['wall_seconds']+read_json(OUT/'evaluation_sessions.json')['wall_seconds']+exposure['CPU_wall_seconds']
    assert gpu<=21600 and cpu_known<=7200 and storage()['new_bytes']<=6*2**30
    protected=protected_check()
    extra=read_json(OUT/'additional_protection.json')
    assert all(sha(ROOT/p)==h for p,h in extra['hashes'].items()),'baseline checkpoints/raw caches changed'
    lock=read_json(OUT/'protocol_lock.json');assert all(sha(ROOT/p)==h for p,h in lock['hashes'].items())
    old=read_json(RF/'evidence_inventory.json')
    assert all(sha(ROOT/p)==d['sha256'] for p,d in old['artifacts'].items()),'original stop evidence changed'
    write_json(OUT/'protected_check_final.json',dict(at=now(),**protected,execution_hashes='UNCHANGED',original_stop_artifacts='UNCHANGED',user_modified=snapshot()))
    write_json(OUT/'resource_summary.json',dict(at=now(),status='WITHIN_BUDGET',GPU_session_wall_seconds=gpu,CPU_only_measured_wall_seconds=cpu_known,
        CPU_accounting='historical separate phase-wall convention; exact process CPU-time is additionally reported for GPU phases. Conservative3600s bound covers the original first-read to main-start interval; an additional600s bound covers small reporting/QA/export CPU commands not individually timed. These overlap measured phases and overestimate CPU-only wall use.',
        GPU_budget_seconds=21600,CPU_only_budget_seconds=7200,storage=storage(),
        earlier_uninstrumented_CPU_phase_wall_upper_bound_seconds=3600,other_reporting_CPU_phase_wall_upper_bound_seconds=600,CPU_only_with_conservative_earlier_bound_seconds=cpu_known+4200))
    assert cpu_known+4200<=7200
    inventory={}
    for d in [CF,RF,UF,CODE]:
        for p in sorted(d.rglob('*')):
            if p.is_file() and '__pycache__' not in p.parts and p!=OUT/'evidence_inventory.json':
                inventory[p.relative_to(ROOT).as_posix()]=dict(sha256=sha(p),bytes=p.stat().st_size)
    write_json(OUT/'evidence_inventory.json',dict(at=now(),status='COMPLETE',decision=read_json(OUT/'decision.json')['status'],artifacts=inventory,
        execution_protocol_sha256=sha(OUT/'protocol_lock.json'),original_protocol_preserved=True,reporting_code_added_after_lock=['report_01.py','finish_01.py'],
        no_additional_seed=True,no_historical45test=True,no_serving_changes=True,no_commit_push=True,storage=storage()))
    print('FINISH_PASS',read_json(OUT/'decision.json')['status'],'GPU_hours',gpu/3600,flush=True)

if __name__=='__main__':main()
