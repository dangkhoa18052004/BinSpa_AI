"""RR04 selection and bounded two-seed confirmation, without changing the chosen profile/cap."""
import json
from .common import ROOT, RUNS, REPORT, now, sha, read_json, write_json
from .recall_recovery import RR, CFG
from .chain_recovery_finetune import call


def main():
    shortlist=RR/'finetune/finalist_selection.json'
    if not shortlist.exists():
        options=[]
        for recipe in ['A','B']:
            rid=f'skin_multicondition_v1_rr_ft_{recipe}_s42_full_20261112_01'
            m=read_json(RR/'finetune'/rid/'metrics.json'); options.extend(m['options'])
        passed=[o for o in options if o['meets_keep_rule']]
        if passed:
            top=max(o['point']['micro_recall'] for o in passed)
            selected=min([o for o in passed if top-o['point']['micro_recall']<=.01],key=lambda o:(o['latency_ms']['p95'],o['mean_passes'],o['cap']))
        else: selected=None
        write_json(shortlist,dict(at=now(),selected=selected,all_options=options,
            confirmation_policy='Freeze seed42 recipe/profile/output cap and deploy checkpoint. Seeds43/44 start from same original YOLO seed44 weights. Keep fine-tune only if all three pass the locked RR rule at frozen cap; otherwise fallback B0. No additional profile/cap/recipe search.',
            max_confirmation_runs=2,test_read=False))
    selected=read_json(shortlist)['selected']; checks=[]
    if selected:
        recipe=selected['recipe']; cap=selected['cap']
        for seed in [43,44]:
            rid=f'skin_multicondition_v1_rr_ft_{recipe}_s{seed}_full_20261112_01'
            path=RUNS/rid/'run_manifest.json'; man=read_json(path) if path.exists() else None
            if not man or man['status']!='COMPLETE':
                args=['--recipe',recipe,'--seed',str(seed),'--mode','full','--run-id',rid]+(['--resume'] if man else [])
                if call('scripts.skin_multicondition_v1.train_recovery',args,f'confirm_s{seed}'): raise RuntimeError('Confirmation training failed')
            if call('scripts.skin_multicondition_v1.evaluate_recovery_finetune',['--run-id',rid,'--cap',str(cap)],f'evaluate_s{seed}'):
                raise RuntimeError('Confirmation evaluation failed')
            options=read_json(RR/'finetune'/rid/'metrics.json')['options']; checks.append(next(o for o in options if o['cap']==cap))
    retained=bool(selected) and all(o['meets_keep_rule'] for o in checks)
    if retained:
        rid=selected['run_id']; cfg=read_json(CFG)
        result=dict(at=now(),status='COMPLETE',origin='fine_tuned',run_id=rid,weights=str(RUNS/rid/'weights/best.pt'),
            weights_sha256=sha(RUNS/rid/'weights/best.pt'),profile=selected['profile'],cap=selected['cap'],metrics=selected,
            predictions=str(RR/'finetune'/rid/'predictions.jsonl'),quality_outcome='IMPROVED_CANDIDATE',confirmation=checks,
            note='Confirmations vary fine-tuning RNG only; same initial checkpoint. Deploy seed42 frozen before confirmation.')
    else:
        cfg=read_json(CFG); metrics=read_json(RR/'profiles/B0_cap500_metrics.json')
        result=dict(at=now(),status='COMPLETE',origin='baseline',run_id=cfg['detector_run_id'],weights=cfg['weights'],
            weights_sha256=sha(cfg['weights']),profile=dict(imgsz=1280,tile=None,cap=500),cap=500,metrics=metrics,
            predictions=str(RR/'predictions/B0.jsonl'),quality_outcome='NOT_IMPROVED' if selected is None else 'INCONCLUSIVE',confirmation=checks,
            note='No robust fine-tune candidate passes the frozen rule; retain B0. No more training budget opened.')
    write_json(RR/'detector_selection.json',result)
    eligibility=read_json(RR/'finetune_eligibility.json'); eligibility.update(status='COMPLETE',at=now(),outcome=result['quality_outcome'],
        completed_search_runs=2,completed_confirmation_runs=len(checks)); write_json(RR/'finetune_eligibility.json',eligibility)
    print('RR04 COMPLETE',result['origin'],result['quality_outcome'],flush=True)


if __name__=='__main__': main()
