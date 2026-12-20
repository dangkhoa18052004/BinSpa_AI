"""FT-01: lock B0/NB1/C1, data, NB1 schedule, evaluator; byte-for-byte copy of pool/order; FT1 protocol; recipe diff vs NB1."""
import difflib
import shutil
from .common import *

EVAL_FILES = ['scripts/skin_multicondition_v1/evaluation/evaluator.py', 'scripts/skin_multicondition_v1/error_analysis.py', 'scripts/skin_multicondition_v1/recall_recovery.py',
              'scripts/skin_multicondition_v1/adapters/records.py', 'scripts/skin_multicondition_v2/inference.py', 'scripts/skin_multicondition_v4/cache.py',
              'scripts/skin_multicondition_v4/objective.py', 'scripts/skin_multicondition_v4/gates.py', 'scripts/full_train_lr_pilot_v1/search.py', 'scripts/full_train_lr_pilot_v1/infer.py',
              'scripts/optimization_stability_diagnostic/precision_v1/inference.py', 'scripts/post_pilot_inference_audit_v1/engine.py', 'scripts/post_pilot_inference_audit_v1/grid.py']
NB1_REUSED = ['scripts/nb1_parent_context_v1/data.py', 'scripts/nb1_parent_context_v1/engine.py', 'scripts/nb1_parent_context_v1/common.py', 'scripts/nb1_parent_context_v1/checks.py']


def main():
    assert (RF/'preflight.json').exists() and not (CF/'protocol.json').exists()
    task('FT-01', 'IN_PROGRESS', 'lock')
    with session('cpu', 'FT-01_lock'):
        bad = {p: sha(ROOT/p) for p, h in EXPECTED.items() if sha(ROOT/p) != h}
        assert not bad, bad
        for f in ['pool_manifest.jsonl', 'sample_order.jsonl']:
            shutil.copyfile(NB1C/f, CF/f)
            assert sha(CF/f) == sha(NB1C/f)
        nb1p = read_json(NB1C/'protocol.json')
        c1p = read_json(C1C)
        protocol = dict(
            at=now(), version=VERSION, plan_sha256=sha(PLAN), candidate='FT1 (B0-FT-NB1): one 8-class detector', hypothesis='B0 full-weight init + exact NB1 recipe vs NB1 COCO init',
            seed=SEED, runs=1, init=dict(path=str(B0), sha256=B0_SHA, payload='ema', load='DetectionModel(pretrained yaml, nc=8) seeded 2026 as NB1, then load_state_dict(B0 fp32, strict=True); no head re-init; BN buffers kept'),
            source_NB1_protocol=dict(path=str(NB1C/'protocol.json'), sha256=sha(NB1C/'protocol.json')),
            data=dict(nb1p['data'], pool=dict(path=str(CF/'pool_manifest.jsonl'), sha256=sha(CF/'pool_manifest.jsonl'), source=str(NB1C/'pool_manifest.jsonl'), byte_copy=True),
                      order=dict(path=str(CF/'sample_order.jsonl'), sha256=sha(CF/'sample_order.jsonl'), source=str(NB1C/'sample_order.jsonl'), byte_copy=True, note='final interleaved order after NB1 amendment')),
            pool=nb1p['pool'], schedule=nb1p['schedule'], recipe=nb1p['recipe'], augmentation=nb1p['augmentation'], inference=nb1p['inference'],
            evaluation=dict(nb1p['evaluation'], models=['B0', 'NB1_EMA60', 'C1', 'FT1'], scopes=['full40_fixed', 'full40_refit', 'merged_held40'], C1_pipeline=c1p['pipeline'],
                            threshold_search='FT1 only (full40 + 8 folds); B0/NB1/C1 results reused with provenance', axes=['A legacy gate vs B0 (4 comparisons)', 'B relation to C1 (plan 8.3 rules, eps 1e-12)', 'FT1 vs NB1 init question']),
            primary='EMA after epoch 60; live technical only', test='historical 45 not used (no inference, no thresholds, no selection)',
            budget=dict(GPU_hours=4, CPU_hours=4, artifact_GiB=6, reserve_GiB=15), decision_table='plan section 9')
        write_json(CF/'protocol.json', protocol)
        lines = lambda p: (ROOT/p).read_text(encoding='utf8').splitlines()
        train_diff = list(difflib.unified_diff(lines('scripts/nb1_parent_context_v1/train.py'), lines('scripts/b0_ft_nb1_v1/train.py'), 'NB1/train.py', 'FT1/train.py', lineterm='', n=0))
        write_json(RF/'recipe_diff.json', dict(
            at=now(), algorithmic_changes=[dict(item='initial weights', NB1='COCO yolo26s: 696/708 tensors transferred, 12 class-head tensors re-initialized (seeded)', FT1='B0 ema payload: 708/708 tensors strict, FP16->FP32, incl. BN buffers and both heads')],
            unchanged=dict(pool='byte copy (sha equal)', order='byte copy (sha equal)', data_pipeline='scripts/nb1_parent_context_v1/data.py imported (same code object)',
                           optimizer_scheduler_scaler_criterion_EMA='new instances, same constructors/arguments as NB1 Engine.__init__', window_and_end_epoch='inherited from NB1 Engine (same code)',
                           train_args='NB1 train_args() (same function)', param_groups='NB1 param_groups() (same function)', lr_factor='NB1 lr_factor()', export='NB1 export()',
                           environment='same venv (python/torch/cuda/ultralytics equal NB1 preflight)', train_loop='copied; see non_algorithmic diff'),
            non_algorithmic=['paths: configs/runs/reports b0_ft_nb1_v1', 'checkpoint metadata init_sha256 (B0) instead of pretrained_sha256', 'task IDs FT-05/FT-07', 'init_report written for dry-run too',
                             'locks: sampling_lock/training_checks/step0 asserted before run', 'dry-run summary adds NB1 affine reference field'],
            train_py_unified_diff=train_diff, engine='scripts/b0_ft_nb1_v1/engine.py: build_model() replaced; FT1Engine.__init__ mirrors NB1 Engine.__init__ except build_model; save/restore paths/hash keys only'))
        write_json(RF/'input_lock.json', dict(
            at=now(), hashes={p: sha(ROOT/p) for p in EXPECTED}, plan_expected=EXPECTED, all_equal_plan=True,
            B0=dict(path=str(B0), sha256=B0_SHA, role='served model; init source; reference'), NB1=dict(path=str(NB1), sha256=NB1_SHA, role='init-question reference; not retrained'),
            C1=dict(protocol=str(C1C), protocol_sha256=sha(C1C), predictions=str(C1_REC), predictions_sha256=sha(C1_REC), thresholds=str(C1R/'threshold_search/summary.json'),
                    thresholds_sha256=sha(C1R/'threshold_search/summary.json'), role='research benchmark; unchanged'),
            references=dict(B0_predictions=dict(path=str(B0_REC), sha256=sha(B0_REC)), NB1_predictions=dict(path=str(NB1_REC), sha256=sha(NB1_REC)),
                            B0_thresholds={p.parent.name: sha(p) for p in sorted((PP/'threshold_search').glob('B0_P0_*/result.json'))},
                            NB1_thresholds={p.parent.name: sha(p) for p in sorted((NB1R/'threshold_search').glob('NB1_*/result.json'))},
                            C1_thresholds={p.parent.name: sha(p) for p in sorted((C1R/'threshold_search').glob('SYS_*/result.json'))}),
            evaluator_code={f: sha(ROOT/f) for f in EVAL_FILES}, NB1_code_reused={f: sha(ROOT/f) for f in NB1_REUSED},
            NB1_training_lock_code=read_json(NB1R/'training_lock.json')['hashes'], NB1_code_unchanged_since_run={f: sha(ROOT/f) == h for f, h in read_json(NB1R/'training_lock.json')['hashes'].items() if f.startswith('scripts/')},
            test_used=False))
        assert all(read_json(RF/'input_lock.json')['NB1_code_unchanged_since_run'].values()), 'NB1 code changed since its run'
    task('FT-01', 'DONE', 'input_lock.json, recipe_diff.json, configs/b0_ft_nb1_v1/{protocol.json, pool/order byte copies}; only init differs')
    print('LOCK', sha(CF/'protocol.json'), len(train_diff), flush=True)


if __name__ == '__main__':
    main()
