"""Two-stage lock.
  --stage amendment : before ANY run (incl. dry runs): hashes of protocol.json, AMENDMENT.md, base design, pool QA.
  --stage execution : after CPU QA + GPU preflight, before main: + code hashes, preflight verdicts, measured estimates,
                      resume_allowed (A8), run order. Main runs refuse to start unless status == LOCKED.
  python -m scripts.c2_b0_context_ab_v1.lock --stage amendment|execution"""
import argparse
from .common import *


ANALYSIS = {'evaluate.py', 'exposure.py', 'report_build.py', 'lock.py', 'preflight_gpu.py', 'qa_cpu.py', 'qa_prefetch.py', 'preflight.py'}


def analysis_hashes():
    """Analysis/QA code is hashed at lock time; any later change (bug fix) must be listed in POST_LOCK_RECORDS.md with the reason.
    Criteria themselves live in protocol.json (enforced)."""
    return {rel(p): sha(p) for p in sorted(CODE.glob('*.py')) if p.name in ANALYSIS}


def code_hashes():
    """Execution-critical code (training, data, inference, runner): enforced by assert_locked before every main run/inference."""
    files = sorted(p for p in CODE.glob('*.py') if p.name not in ANALYSIS)
    deps = ['scripts/skin_multicondition_v1/train_recovery.py', 'scripts/skin_multicondition_v1/adapters/yolo.py',
            'scripts/post_pilot_inference_audit_v1/engine.py', 'scripts/c2_ft2_b0_routing_v1/route.py',
            'scripts/full_train_lr_pilot_v1/search.py', 'scripts/skin_multicondition_v4/cache.py', 'scripts/skin_multicondition_v4/gates.py',
            'scripts/skin_multicondition_v1/evaluation/evaluator.py', 'configs/skin_multicondition_v1/benchmark.yaml']
    return {**{rel(p): sha(p) for p in files}, **{d: sha(ROOT/d) for d in deps}}


def main(stage):
    if stage == 'amendment':
        assert not LOCK.exists(), 'amendment lock already exists'
        qa = read_json(RF/'pool_qa.json')
        assert qa['status'] == 'PASS'
        write_json(LOCK, dict(status='AMENDMENT_LOCKED', amendment_locked_at=now(), protocol_sha256=sha(PROTOCOL), amendment_sha256=sha(AMENDMENT),
                              design_sha256=sha(DESIGN), design_path=rel(DESIGN), pool_qa_sha256=sha(RF/'pool_qa.json'),
                              arm_manifests={a: sha(UF/'data'/a/'manifest.jsonl') for a in ARMS}, code={}, post_lock_records=[],
                              note='Locked before any training process (dry or main) and before any candidate inference.'))
    else:
        lock = read_json(LOCK)
        assert sha(PROTOCOL) == lock['protocol_sha256'] and sha(AMENDMENT) == lock['amendment_sha256']
        if lock['status'] == 'LOCKED':   # re-lock only before any main run (post-lock record required)
            assert not (UF/'train').exists() and not (UF/'runner_state.json').exists(), 'main already started: no re-lock'
            lock.setdefault('previous_execution_locks', []).append({k: lock[k] for k in ('execution_locked_at', 'code', 'post_lock_records') if k in lock})
        else:
            assert lock['status'] == 'AMENDMENT_LOCKED'
        cq, pg = read_json(RF/'qa_cpu.json'), read_json(RF/'preflight_gpu.json')
        qp = read_json(RF/'qa_prefetch.json')
        assert cq['status'] == 'PASS' and pg['step0']['status'] == 'PASS' and pg['reload']['status'] == 'PASS'
        assert qp['status'] == 'PASS' and pg['prefetch_verdict']['status'] == 'PASS'
        cnt_ok = all(all(v for k, v in c.items() if k not in ('amp_skipped', 'epoch_seconds', 'peak_reserved_GiB')) for c in pg['counts_D1p'].values())
        assert cnt_ok, pg['counts_D1p']
        rv = pg['resume_verdict']
        lock['post_lock_records'] = [dict(id='PL1', path=rel(RF/'POST_LOCK_RECORDS.md'), sha256=sha(RF/'POST_LOCK_RECORDS.md'),
                                          evidence=[rel(RF/'qa_prefetch.json'), rel(RF/'preflight_gpu.json')]),
                                     dict(id='PL2', path=rel(RF/'POST_LOCK_RECORDS.md'), sha256=sha(RF/'POST_LOCK_RECORDS.md')),
                                     dict(id='PL3', path=rel(RF/'POST_LOCK_RECORDS.md'), sha256=sha(RF/'POST_LOCK_RECORDS.md'))]
        lock.update(status='LOCKED', execution_locked_at=now(), code=code_hashes(), analysis_code_at_lock=analysis_hashes(), qa_cpu_sha256=sha(RF/'qa_cpu.json'), qa_prefetch_sha256=sha(RF/'qa_prefetch.json'),
                    preflight_gpu_sha256=sha(RF/'preflight_gpu.json'), resume_allowed=rv['resume_allowed'], resume_verdict=rv,
                    estimates=dict(per_run_seconds=pg['estimate']['per_run_seconds'], inference_seconds=pg['estimate']['inference_seconds_per_model_est']),
                    run_order=ORDER, gpu_used_before_main_hours=used('gpu')/3600)
        write_json(LOCK, lock)
    print(json.dumps(read_json(LOCK), indent=1)[:2500])


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['amendment', 'execution'])
    main(ap.parse_args().stage)
