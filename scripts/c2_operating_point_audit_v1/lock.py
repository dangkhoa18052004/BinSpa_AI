"""Lock protocol, code and input hashes BEFORE any new metric of this round is computed.
  python -m scripts.c2_operating_point_audit_v1.lock"""
from .common import *


def main():
    assert not LOCK.exists(), 'already locked'
    assert not any((RF/f).exists() for f in ('reference_reproduction.json', 'hyp_status.json', 'threshold_prediction_decomposition.csv'))
    code = {rel(p): sha(p) for p in sorted(CODE.glob('*.py'))}
    inputs = {rel(p): sha(p) for p in [VAL, FOLDS, B0_REC, C2_REC, ABR/'metrics_by_seed.csv', ABR/'run_summary.csv', ABR/'protected_baseline.json', ABR/'decision.json']}
    for n in CELLS+SYSTEMS:
        inputs[rel(record_path(n))] = sha(record_path(n))
    for c in CELLS:
        inputs[rel(AB/'predictions'/c/'inference_qa.json')] = sha(AB/'predictions'/c/'inference_qa.json')
        for f in ('epoch_log.jsonl', 'run_manifest.json'):
            p = AB/'train'/f'c2_b0_context_ab_v1_{c}'/f
            inputs[rel(p)] = sha(p)
    for n, (d, pre) in THR_DIRS.items():
        for f in folds():
            p = d/f"{pre}_{f['name']}/result.json"
            inputs[rel(p)] = sha(p)
    raw = {}
    for name, d in [('B0', B0_RAW), ('FT2', FT2_RAW)]+[(c, AB/'raw'/c) for c in CELLS]:
        raw[name] = digest({p.name: sha(p) for p in sorted(d.glob('*.npz'))})
    user = {p: sha(ROOT/p) for p in USER_MODIFIED}
    lock = dict(status='LOCKED', at=now(), protocol=rel(PROTOCOL), protocol_sha256=sha(PROTOCOL), code=code, inputs=inputs, raw_cache_digests=raw,
                user_modified_files=user, new_metrics_computed_before_lock=False,
                models=dict(B0='models/candidates/skin_multicondition_v1_rr1/detector.pt sha fcf6a551... (not loaded)',
                            cells='EMA last.pt epoch 30 of c2_b0_context_ab_v1 A/B x 42/43/44 (not loaded)', FT2='FT2_2026 (not loaded)'),
                profile='P0 top500 (detector) / C2 routing top500 (system), see protocol inputs.profile',
                note='reproduction of historical metrics runs after this lock and before any new analysis')
    write_json(LOCK, lock)
    print('LOCKED', lock['protocol_sha256'][:12], len(inputs), 'inputs', len(code), 'code files')


if __name__ == '__main__':
    main()
