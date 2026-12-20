"""FT-05 resource estimate (clean re-measurement) + FT-06 final lock of training/evaluation/decision before the main run."""
from .common import *

TRAIN_CODE = ['scripts/b0_ft_nb1_v1/common.py', 'scripts/b0_ft_nb1_v1/engine.py', 'scripts/b0_ft_nb1_v1/train.py',
              'scripts/nb1_parent_context_v1/data.py', 'scripts/nb1_parent_context_v1/engine.py', 'scripts/nb1_parent_context_v1/common.py']
EVAL_CODE = ['scripts/skin_multicondition_v1/evaluation/evaluator.py', 'scripts/skin_multicondition_v1/error_analysis.py', 'scripts/skin_multicondition_v4/cache.py',
             'scripts/skin_multicondition_v4/objective.py', 'scripts/skin_multicondition_v4/gates.py', 'scripts/full_train_lr_pilot_v1/search.py',
             'scripts/post_pilot_inference_audit_v1/engine.py', 'scripts/full_train_lr_pilot_v1/infer.py', 'scripts/skin_multicondition_v2/inference.py']


def main():
    protected_check()
    assert not (RF/'training_lock.json').exists() and not (UF/'train').exists() and not FT1_REC.exists()
    for f in ['training_checks.json', 'step0_reproduction.json', 'data_parity.json']:
        assert read_json(RF/f)['status'] == 'PASS', f
    assert read_json(RF/'dryrun.json')['status'] == 'PASS'
    clean = read_json(RF/'speed_after_power_fix.json')
    spw = clean['median_after_first']
    est = dict(at=now(), status='OK', dryrun=dict(technical='PASS', s_per_update=read_json(RF/'dryrun.json')['s_per_update'], timing_valid=False,
                                                 reason='machine throttled (system-level CPU slowdown; user GPU apps also present at the time)'),
               clean_measurement=dict(file='speed_after_power_fix.json', windows=len(clean['seconds_per_window']), median_s_per_update=spw, peak_reserved_GiB=clean['peak_reserved_GiB'],
                                      conditions='after the user closed GPU apps and fixed power/performance mode; no other GPU compute process'),
               NB1_reference_s_per_update=read_json(NB1R/'dryrun.json')['s_per_update'], projected_main_hours=(UPDATES*spw+240)/3600,
               GPU_used_hours=used('gpu')/3600, GPU_limit_hours=4, projected_total_GPU_hours=used('gpu')/3600+(UPDATES*spw+240)/3600+0.25,
               RAM_cache_GiB=read_json(RF/'dryrun.json')['cache_GiB'], within_budget=used('gpu')/3600+(UPDATES*spw+240)/3600+0.25 < 4)
    write_json(RF/'resource_estimate.json', est)
    assert est['within_budget']
    task('FT-05', 'DONE', f"dryrun.json PASS (50 updates, finite, weights deleted); resource_estimate.json: clean {spw:.3f}s/update, main ~{est['projected_main_hours']:.2f}h, total ~{est['projected_total_GPU_hours']:.2f}/4h")
    task('FT-06', 'IN_PROGRESS', 'locks')
    with session('cpu', 'FT-06_lock'):
        hashes = {p: sha(ROOT/p) for p in ['configs/b0_ft_nb1_v1/protocol.json', 'configs/b0_ft_nb1_v1/pool_manifest.jsonl', 'configs/b0_ft_nb1_v1/sample_order.jsonl',
                                           'models/candidates/skin_multicondition_v1_rr1/detector.pt', 'models/phase1/pretrained/yolo26s.pt', 'datasets/skin_multicondition_v1/coco/train.json']+TRAIN_CODE}
        write_json(RF/'evaluation_lock.json', dict(
            at=now(), status='LOCKED', primary_checkpoint='runs/b0_ft_nb1_v1/train/final_EMA.pt (EMA after epoch 60); live technical only; no epoch 20/40/live scoring',
            profile='P0 single detector (full + tile1920 ov25%, 1280 rect, FP16 fused one2one, floor .001, per-pass cap2000, NMS .70, cap2000, top500 before thresholds)',
            wrapper='scripts.post_pilot_inference_audit_v1.engine.PassPredictor', val=dict(path=str(DATA/'coco/val.json'), sha256=sha(DATA/'coco/val.json'), images=40, GT=4491),
            folds=dict(path=str(FOLDS), sha256=sha(FOLDS)), references=read_json(RF/'input_lock.json')['references'], C1=read_json(RF/'input_lock.json')['C1'],
            search='scripts/full_train_lr_pilot_v1/search.py search() unchanged (65 quantiles fit-only + endpoints/maxF1, <=70/class, 6x6, <=21000), reference B0 cache, FT1 only: full40 + 8 folds; CONFIG set to this round config in-process only',
            scopes=['full40_fixed (B0 historical thresholds, descriptive)', 'full40_refit', 'merged_held40'],
            gates=dict(code=str(GATES), sha256=sha(GATES), comparisons=['full_vs_deployed', 'full_vs_B0_refit', 'held_vs_deployed (B0 deployed full40 reference kept)', 'held_vs_B0_refit'],
                       aggregate='PASS needs all 4 PASS and no unsupported protected; None -> INSUFFICIENT_SUPPORT'),
            C1_relation_rules=dict(metrics=['recall', 'small_recall', 'precision', 'AP50_95', 'macro_acne_recall', 'macro_F1', 'FP_per_image (lower better)', 'per-class recall', 'per-class precision'], eps=1e-12,
                                   OBSERVED_DOMINANCE_OVER_C1='both full40_refit and merged_held40: none worse than C1, and >=1 of R/tiny/P/FP/AP strictly better at merged-held',
                                   MATCHED_C1_OBSERVED='all equal within eps in both scopes', BELOW_C1_OBSERVED='none better and >=1 worse (both scopes)',
                                   TRADEOFF_WITH_C1='otherwise (some better, some worse) or scopes disagree; list items', INSUFFICIENT_SUPPORT='any metric undefined'),
            init_question='FT1 vs NB1-COCO: all deltas, GT transitions, paired bootstrap, same scopes; one seed, no general claim',
            analysis=dict(transitions='FT1 vs B0, NB1, C1 by annotation ID, both scopes', bootstrap='2000 paired, seed 2026, 8 inferred groups (fold held sets)',
                          panel='<=24, losses before gains, nodule->hypertrophic->atrophic->melasma->tiny, sorted by annotation ID, FT1 vs B0 merged-held',
                          latency='B0/C1/FT1 same session, 40 val, warmup 5/model, CUDA sync, order rotated by image index, decode+preprocess+forward+merge, p50/p95/ratio/passes/VRAM'),
            evaluator_code={f: sha(ROOT/f) for f in EVAL_CODE}, test='not used', decision_table='plan section 9'))
        write_json(RF/'training_lock.json', dict(
            at=now(), status='LOCKED', hashes=hashes, B0=dict(path=str(B0), sha256=B0_SHA, payload='ema'), environment=read_json(RF/'preflight.json')['environment'],
            effective_config=read_json(RF/'effective_config.json')['effective'], recipe=read_json(CF/'protocol.json')['recipe'], schedule=read_json(CF/'protocol.json')['schedule'],
            QA=dict(training_checks=read_json(RF/'training_checks.json')['status'], step0=read_json(RF/'step0_reproduction.json')['status'], data_parity=read_json(RF/'data_parity.json')['status'],
                    init_exact=read_json(RF/'init_report.json')['exact_equal_after_cast'], dryrun='PASS'),
            run=dict(seed=SEED, epochs=EPOCHS, updates=UPDATES, primary='final_EMA.pt', checkpoints='last.pt every 25 updates and each epoch; epoch 20/40/60; final_EMA/final_live',
                     stop=['nonfinite loss', 'invalid state', '5 consecutive AMP retries', 'hash/parity break', 'resource limit (save last.pt, INCOMPLETE_RESOURCE)'], resume='only own last.pt with protocol hash'),
            evaluation_lock_sha256=sha(RF/'evaluation_lock.json'), plan_sha256=sha(PLAN), budget=LIMITS, resource_estimate=est))
        write_json(RF/'protocol_lock.json', dict(at=now(), protocol_sha256=sha(CF/'protocol.json'), training_lock_sha256=sha(RF/'training_lock.json'), evaluation_lock_sha256=sha(RF/'evaluation_lock.json'),
                                                  code=code_hashes(), FT1_metrics_seen=False, val_used_so_far='step0 reproduction of B0 only (3 images)'))
    task('FT-06', 'DONE', f"training_lock.json, evaluation_lock.json, protocol_lock.json (protocol {sha(CF/'protocol.json')[:12]})")
    print('LOCKED', est['projected_main_hours'], est['projected_total_GPU_hours'], flush=True)


if __name__ == '__main__':
    main()
