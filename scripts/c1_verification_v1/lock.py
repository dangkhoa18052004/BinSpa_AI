"""C1-01: lock checkpoints, routing, the three threshold vectors (read from source artifacts, compared to the plan table), P0/evaluator/gate code.
No new metric is computed here."""
from .common import *

SOURCES = {
    'B0_deployed': [(ROOT/'models/candidates/skin_multicondition_v1_rr1/thresholds.json', ('thresholds',)),
                    (ROOT/'models/candidates/skin_multicondition_v1_rr1/bundle.json', ('thresholds',)),
                    (ROOT/'configs/full_train_lr_pilot_v1/protocol.json', ('historical_thresholds',))],
    'B0_valfit': [(PP/'threshold_search/B0_P0_full/result.json', ('thresholds',)),
                  (OLD/'threshold_search/summary.json', ('B0_full',))],
    'C1_valfit': [(OLD/'threshold_search/SYS_full/result.json', ('thresholds',)),
                  (OLD/'threshold_search/summary.json', ('SYS_full',))],
}
CODE_FILES = ['scripts/post_pilot_inference_audit_v1/engine.py', 'scripts/post_pilot_inference_audit_v1/grid.py', 'scripts/full_train_lr_pilot_v1/infer.py',
              'scripts/skin_multicondition_v2/inference.py', 'scripts/skin_multicondition_v1/recall_recovery.py', 'scripts/skin_multicondition_v1/adapters/records.py',
              'scripts/optimization_stability_diagnostic/precision_v1/inference.py', 'scripts/skin_multicondition_v4/cache.py', 'scripts/skin_multicondition_v4/gates.py',
              'scripts/skin_multicondition_v4/common.py', 'scripts/skin_multicondition_v1/evaluation/evaluator.py', 'scripts/skin_multicondition_v1/error_analysis.py',
              'scripts/b0_nb1_class_routing_v1/route.py']


def get(d, keys):
    for k in keys:
        d = d[k]
    return d


def main():
    protected_check()
    assert not (RR/'threshold_lock.json').exists()
    assert not (RR/'metrics.json').exists() and not (UR/'raw').exists(), 'lock must precede any new metric/inference'
    task('C1-01', 'IN_PROGRESS', 'lock')
    with session('cpu', 'C1-01_lock'):
        assert sha(B0) == B0_SHA and sha(NB1) == NB1_SHA
        man = read_json(ROOT/'runs/nb1_parent_context_v1/train/run_manifest.json')
        assert man['status'] == 'COMPLETE' and man['checkpoints']['final_EMA.pt'] == NB1_SHA
        b0run = read_json(ROOT/'runs/skin_multicondition_v1/skin_multicondition_v1_rr_ft_B_s42_full_20261112_01/run_manifest.json')
        assert b0run['checkpoints']['best.pt'] == B0_SHA
        oldp = read_json(OLD_CFG)
        assert {k: v for k, v in oldp['routing'].items()} == {LABELS[k]: ROUTE[k] for k in range(8)}
        assert sha(OLD_CFG) == read_json(OLD/'handoff.json')['hashes']['protocol']
        assert sha(GATES) == GATES_SHA == read_json(OLD/'gates.json')['gate_sha256']
        code = {f: sha(ROOT/f) for f in CODE_FILES}
        assert code['scripts/b0_nb1_class_routing_v1/route.py'] == read_json(OLD/'handoff.json')['code']['scripts/b0_nb1_class_routing_v1/route.py']
        write_json(RR/'candidate_lock.json', dict(
            at=now(), candidate='C1', definition='two-checkpoint system with fixed class routing; not a new checkpoint; no weights copied',
            checkpoints=dict(B0=dict(path=str(B0), sha256=B0_SHA, run=b0run['run_id'], checkpoint='best.pt (epoch 7)'),
                             NB1=dict(path=str(NB1), sha256=NB1_SHA, run_manifest=str(ROOT/'runs/nb1_parent_context_v1/train/run_manifest.json'), checkpoint='final_EMA.pt (EMA after epoch 60)')),
            not_used=['final_live.pt', 'checkpoint_epoch_20/40/60.pt', 'other seeds', 'serving weights not verified by hash'],
            routing={LABELS[k]: ROUTE[k] for k in range(8)}, routing_class_ids=dict(NB1=[1, 2], B0=[0, 3, 4, 5, 6, 7]),
            routing_rule='one source per class; no per-image/per-lesion/confidence/GT source selection; no other routing tried',
            pipeline=oldp['pipeline'], old_protocol=dict(path=str(OLD_CFG), sha256=sha(OLD_CFG)), code=code,
            gate=dict(path=str(GATES), sha256=sha(GATES), matches_old_round=True, formula_changed=False)))
        out, problems = {}, []
        for pol, srcs in SOURCES.items():
            vals = []
            for path, keys in srcs:
                v = [float(x) for x in get(read_json(path), keys)]
                vals.append(dict(path=str(path), key='.'.join(keys), sha256=sha(path), vector=v, equals_plan=v == PLAN_THRESHOLDS[pol]))
                if v != PLAN_THRESHOLDS[pol]:
                    problems.append((pol, str(path)))
            out[pol] = dict(vector=PLAN_THRESHOLDS[pol], sources=vals, primary_source=vals[0]['path'])
        assert not problems, f'threshold provenance mismatch: {problems}'
        c1 = read_json(OLD/'threshold_search/SYS_full/result.json')
        b0 = read_json(PP/'threshold_search/B0_P0_full/result.json')
        diff = [LABELS[k] for k in range(8) if PLAN_THRESHOLDS['B0_deployed'][k] != PLAN_THRESHOLDS['B0_valfit'][k]]
        write_json(RR/'threshold_lock.json', dict(
            at=now(), order=LABELS, policies=out,
            provenance=dict(
                B0_deployed='historical B0 thresholds frozen before V1 historical test (models/candidates/skin_multicondition_v1_rr1/thresholds.json: "validation only; frozen before historical test")',
                B0_valfit=dict(fit_ids=b0['fit_ids'], held_ids=b0['held_ids'], fit_TP=b0['fit_metrics']['TP'], fit_FP=b0['fit_metrics']['FP'], evaluations=b0['evaluations'], protocol_sha256=b0['protocol_sha256'], grid_sha256=b0['grid_sha256']),
                C1_valfit=dict(fit_ids=c1['fit_ids'], held_ids=c1['held_ids'], fit_TP=c1['fit_metrics']['TP'], fit_FP=c1['fit_metrics']['FP'], evaluations=c1['evaluations'], protocol_sha256=c1['protocol_sha256'], grid_sha256=c1['grid_sha256'])),
            same_fit_images=b0['fit_ids'] == c1['fit_ids'], fit_images=len(c1['fit_ids']),
            B0_deployed_vs_valfit_differ_in=diff,
            rules=['no threshold search in this round', 'full40 vectors only; no 8-fold average; no per-fold assignment to cohort images',
                   'three policies scored on the same images/annotations/cap/evaluator', 'B0 policies kept separate even if val metrics equal'],
            new_metrics_seen=False))
    task('C1-01', 'DONE', f'candidate_lock.json, threshold_lock.json; 3 vectors match plan & sources; B0 deployed/valfit differ in {diff}')
    print('LOCKED', diff, flush=True)


if __name__ == '__main__':
    main()
