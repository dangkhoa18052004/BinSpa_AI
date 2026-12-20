"""F2-05 resource estimate (from the dry-run) + F2-06 final lock of training/evaluation/decision before the main run."""
from .common import *
from .lock import DECISION

TRAIN_CODE = ['scripts/ft2_shifted_context_v1/common.py', 'scripts/ft2_shifted_context_v1/engine.py', 'scripts/ft2_shifted_context_v1/train.py',
              'scripts/b0_ft_nb1_v1/engine.py', 'scripts/b0_ft_nb1_v1/common.py',
              'scripts/nb1_parent_context_v1/data.py', 'scripts/nb1_parent_context_v1/engine.py', 'scripts/nb1_parent_context_v1/common.py']
EVAL_CODE = ['scripts/skin_multicondition_v1/evaluation/evaluator.py', 'scripts/skin_multicondition_v1/error_analysis.py', 'scripts/skin_multicondition_v4/cache.py',
             'scripts/skin_multicondition_v4/objective.py', 'scripts/skin_multicondition_v4/gates.py', 'scripts/full_train_lr_pilot_v1/search.py',
             'scripts/post_pilot_inference_audit_v1/engine.py', 'scripts/full_train_lr_pilot_v1/infer.py', 'scripts/skin_multicondition_v2/inference.py']


def main():
    protected_check()
    assert not (RF/'training_lock.json').exists() and not (UF/'train').exists() and not FT2_REC.exists()
    for f in ['training_checks.json', 'step0_reproduction.json', 'data_parity.json', 'dryrun.json']:
        assert read_json(RF/f)['status'] == 'PASS', f
    dr = read_json(RF/'dryrun.json')
    spw = dr['median_s_per_update_after_first']
    main_h = (UPDATES*spw+dr['cache_warm_s']+300)/3600
    est = dict(at=now(), status='OK', dryrun=dict(technical='PASS', updates=dr['updates'], s_per_update_incl_first=dr['s_per_update'], median_s_per_update=spw, timing_valid=True,
                                                 conditions=f"no other GPU compute process; gpu apps at end: {dr['gpu_apps']} (own process)"),
               FT1_main_s_per_update=read_json(FT1U/'train/run_manifest.json')['session_seconds']/UPDATES, projected_main_hours=main_h,
               GPU_used_hours=used('gpu')/3600, GPU_limit_hours=4, projected_total_GPU_hours=used('gpu')/3600+main_h+0.3,
               RAM=dict(cache_GiB=dr['cache_GiB'], cache_views=dr['cache_views'], process_GiB=dr['RAM_used_GiB'], available_after_GiB=dr['RAM_available_after_GiB'],
                        note='whole pool resident (no eviction); bounded cache, nothing augmented written to disk'),
               within_budget=used('gpu')/3600+main_h+0.3 < 4)
    write_json(RF/'resource_estimate.json', est)
    assert est['within_budget']
    task('F2-05', 'DONE', f"dryrun.json PASS (50 updates, finite, weights deleted); resource_estimate.json: {spw:.3f}s/update, main ~{main_h:.2f}h, total ~{est['projected_total_GPU_hours']:.2f}/4h")
    task('F2-06', 'IN_PROGRESS', 'locks')
    with session('cpu', 'F2-06_lock'):
        hashes = {p: sha(ROOT/p) for p in ['configs/ft2_shifted_context_v1/protocol.json', 'configs/ft2_shifted_context_v1/pool_manifest.jsonl', 'configs/ft2_shifted_context_v1/sample_order.jsonl',
                                           'models/candidates/skin_multicondition_v1_rr1/detector.pt', 'models/phase1/pretrained/yolo26s.pt', 'datasets/skin_multicondition_v1/coco/train.json']+TRAIN_CODE}
        ft1ev = read_json(FT1R/'evaluation_lock.json')
        write_json(RF/'evaluation_lock.json', dict(
            at=now(), status='LOCKED', primary_checkpoint='runs/ft2_shifted_context_v1/train/final_EMA.pt (EMA after epoch 60); live technical only; no epoch 20/40/live scoring',
            profile=ft1ev['profile'], wrapper=ft1ev['wrapper'], val=dict(path=str(DATA/'coco/val.json'), sha256=sha(DATA/'coco/val.json'), images=40, GT=4491),
            folds=dict(path=str(FOLDS), sha256=sha(FOLDS)), references=read_json(RF/'input_lock.json')['references'], C1=read_json(RF/'input_lock.json')['C1'], FT1=read_json(RF/'input_lock.json')['FT1'],
            models=['B0', 'NB1', 'C1', 'FT1', 'FT2'],
            search='scripts/full_train_lr_pilot_v1/search.py search() unchanged (65 quantiles fit-only + endpoints/maxF1, <=70/class, 6x6, <=21000), reference B0 cache, FT2 only: full40 + 8 folds (fit35/held5); held score/GT never used; CONFIG set to FT2 config in-process only',
            scopes=['full40_fixed (B0 historical thresholds, descriptive)', 'full40_refit', 'merged_held40 (primary)'],
            gates=dict(ft1ev['gates'], note='A: legacy gate vs B0, 4 comparisons unchanged'), C1_relation_rules=ft1ev['C1_relation_rules'],
            FT2_vs_FT1=DECISION['manifest_effect_vs_FT1'], decision=DECISION,
            analysis=dict(transitions='FT2 vs B0, NB1, C1, FT1 by annotation ID, both scopes', bootstrap='2000 paired, seed 2026, 8 inferred groups (fold held sets)',
                          panels='two panels <=24 cases each (FT2 vs B0, FT2 vs FT1), merged-held thresholds; losses before gains, nodule->hypertrophic->atrophic->melasma->tiny, sorted by annotation ID',
                          latency='B0/C1/FT1/FT2 same session, 40 val, warmup 5/model, CUDA sync, order rotated by image index, decode+preprocess+forward+merge, p50/p95/ratio/passes/VRAM'),
            evaluator_code={f: sha(ROOT/f) for f in EVAL_CODE}, evaluator_equal_FT1={f: ft1ev['evaluator_code'].get(f) == sha(ROOT/f) for f in EVAL_CODE}, test='not used'))
        write_json(RF/'training_lock.json', dict(
            at=now(), status='LOCKED', hashes=hashes, B0=dict(path=str(B0), sha256=B0_SHA, payload='ema', note='fresh init; not FT1/NB1/dry-run'), environment=read_json(RF/'preflight.json')['environment'],
            effective_config=read_json(RF/'effective_config.json')['effective'], effective_equal_FT1=read_json(RF/'effective_config.json')['comparison']['effective_equal_FT1'],
            recipe=read_json(CF/'protocol.json')['recipe'], schedule=read_json(CF/'protocol.json')['schedule'], only_change_vs_FT1=read_json(CF/'protocol.json')['only_change_vs_FT1'],
            QA=dict(training_checks=read_json(RF/'training_checks.json')['status'], step0=read_json(RF/'step0_reproduction.json')['status'], data_parity=read_json(RF/'data_parity.json')['status'],
                    init_exact=read_json(RF/'init_report.json')['exact_equal_after_cast'], dryrun='PASS', input_panel=read_json(RF/'training_checks.json')['input_panel']['review']),
            run=dict(seed=SEED, epochs=EPOCHS, updates=UPDATES, primary='final_EMA.pt', checkpoints='last.pt every 25 updates and each epoch; epoch 20/40/60; final_EMA/final_live',
                     stop=['nonfinite loss', 'invalid state', '5 consecutive AMP retries', 'hash/parity break', 'resource limit (save last.pt, INCOMPLETE_RESOURCE)'],
                     resume='only own FT2 last.pt with protocol/order/pool hashes', no_val_during_training=True, no_early_stop=True, no_epoch_selection=True, cache_GiB=CACHE_GiB),
            evaluation_lock_sha256=sha(RF/'evaluation_lock.json'), budget=LIMITS, resource_estimate=est))
        write_json(RF/'protocol_lock.json', dict(at=now(), protocol_sha256=sha(CF/'protocol.json'), training_lock_sha256=sha(RF/'training_lock.json'), evaluation_lock_sha256=sha(RF/'evaluation_lock.json'),
                                                  code=code_hashes(), FT2_metrics_seen=False, val_used_so_far='step0 reproduction of B0 only (3 images)'))
        assert all(read_json(RF/'evaluation_lock.json')['evaluator_equal_FT1'].values())
    task('F2-06', 'DONE', f"training_lock.json, evaluation_lock.json, protocol_lock.json (protocol {sha(CF/'protocol.json')[:12]})")
    print('LOCKED', est['projected_main_hours'], est['projected_total_GPU_hours'], flush=True)


if __name__ == '__main__':
    main()
