"""S-06: resource estimate from both dry-runs + training/evaluation locks for BOTH seeds before the first main run."""
from .common import *

TRAIN_CODE = ['scripts/c2_seed_stability_v1/common.py', 'scripts/c2_seed_stability_v1/engine.py', 'scripts/c2_seed_stability_v1/train.py', 'scripts/c2_seed_stability_v1/schedule.py',
              'scripts/b0_ft_nb1_v1/engine.py', 'scripts/b0_ft_nb1_v1/common.py', 'scripts/nb1_parent_context_v1/data.py', 'scripts/nb1_parent_context_v1/engine.py', 'scripts/nb1_parent_context_v1/common.py']


def main():
    protected_check()
    assert not (RF/'training_lock.json').exists() and not any((US(s)/'train').exists() for s in SEEDS_NEW)
    dr = {s: read_json(RS(s)/'dryrun.json') for s in SEEDS_NEW}
    qa = {s: read_json(RS(s)/'training_checks.json')['status'] for s in SEEDS_NEW}
    assert all(v['status'] == 'PASS' for v in dr.values()) and all(v == 'PASS' for v in qa.values())
    per_run_h = {s: (UPDATES*dr[s]['median_s_per_update_after_first']+dr[s]['cache_warm_s']+300)/3600 for s in SEEDS_NEW}
    est = dict(at=now(), dryruns={str(s): dict(median_s_per_update=v['median_s_per_update_after_first'], warm_s=v['cache_warm_s'], peak_reserved_GiB=v['peak_reserved_GiB'], RAM_available_after_GiB=v['RAM_available_after_GiB'])
                                  for s, v in dr.items()}, projected_main_hours=per_run_h, GPU_used_hours=used('gpu')/3600, inference_eval_reserve_hours=.3,
               projected_total_GPU_hours=used('gpu')/3600+sum(per_run_h.values())+.3, limit=4, FT2_2026_main_hours=read_json(FT2U/'train/run_manifest.json')['session_seconds']/3600)
    est['within_budget'] = est['projected_total_GPU_hours'] < 4
    write_json(RF/'resource_estimate.json', est)
    assert est['within_budget']
    task('S-06', 'IN_PROGRESS', f"dry-runs PASS; estimate {est['projected_total_GPU_hours']:.2f}/4 GPU h")
    with session('cpu', 'S-06_lock'):
        p = read_json(CF/'protocol.json')
        hashes = {f'configs/{VERSION}/protocol.json': sha(CF/'protocol.json'), f'configs/{VERSION}/pool_manifest.jsonl': sha(CF/'pool_manifest.jsonl'),
                  **{f'configs/{VERSION}/seed{s}/sample_order.jsonl': sha(CS(s)/'sample_order.jsonl') for s in SEEDS_NEW},
                  'models/candidates/skin_multicondition_v1_rr1/detector.pt': B0_SHA, 'datasets/skin_multicondition_v1/coco/train.json': sha(DATA/'coco/train.json'), **{f: sha(ROOT/f) for f in TRAIN_CODE}}
        write_json(RF/'evaluation_lock.json', dict(at=now(), status='LOCKED', primary='runs/c2_seed_stability_v1/seed{43,44}/train/final_EMA.pt (EMA after epoch 60)', evaluation=p['evaluation'],
                                                    C2_pipeline=p['C2_pipeline'], routing=p['routing'], stability_rule=p['stability_rule'], next_action=p['next_action'],
                                                    evaluator_code={f: sha(ROOT/f) for f in p['evaluation']['evaluator_code']}, test='not used'))
        write_json(RF/'training_lock.json', dict(at=now(), status='LOCKED', hashes=hashes, seeds=SEEDS_NEW, recipe=p['recipe'], seed_scope=p['seed_scope'], budget_per_run=p['budget_per_run'],
                                                  QA={str(s): dict(training_checks=qa[s], dryrun=dr[s]['status']) for s in SEEDS_NEW}, stop=p['stop'], resume=p['resume'],
                                                  run=dict(order='seed 43 then seed 44, sequential', primary='final_EMA.pt per seed', checkpoints='last.pt every 25 updates and each epoch; epoch 20/40/60; final_EMA/final_live',
                                                           no_val_during_training=True, no_early_stop=True, no_epoch_selection=True, cache_GiB=CACHE_GiB),
                                                  evaluation_lock_sha256=sha(RF/'evaluation_lock.json'), resource_estimate=est, budget=LIMITS))
        lk = read_json(RF/'protocol_lock.json')
        lk.update(training_lock_sha256=sha(RF/'training_lock.json'), evaluation_lock_sha256=sha(RF/'evaluation_lock.json'), code_at_training_lock=code_hashes(), locked_before_first_main=True)
        write_json(RF/'protocol_lock.json', lk)
    task('S-06', 'DONE', f"dryrun.json x2 PASS; resource_estimate.json ({est['projected_total_GPU_hours']:.2f}/4 GPU h); training_lock.json + evaluation_lock.json (both seeds) before first main")
    print('LOCKED', per_run_h, est['projected_total_GPU_hours'], flush=True)


if __name__ == '__main__':
    main()
