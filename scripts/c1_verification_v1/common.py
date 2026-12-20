"""C1 verification round: paths, locked constants, ledger, task board, protected-file checks.

Writes only under configs/reports/runs/scripts c1_verification_v1 (plus the project's shared transient GPU lock file).
Old-round modules are imported read-only; no old global is reassigned.
"""
import csv
import os
import shutil
import time
from contextlib import contextmanager, nullcontext
from scripts.skin_multicondition_v1.common import (ROOT, DATA, LABELS, Path, now, sha, read_json, read_jsonl,
                                                   write_json, write_csv, jsonl, command)

VERSION = 'c1_verification_v1'
RR = ROOT/'reports'/VERSION
CR = ROOT/'configs'/VERSION
UR = ROOT/'runs'/VERSION
CODE = ROOT/'scripts'/VERSION
PLAN = ROOT/'docs/AGENT_EXECUTION_PLAN_C1_VERIFICATION.md'

B0 = ROOT/'models/candidates/skin_multicondition_v1_rr1/detector.pt'
B0_SHA = 'fcf6a55130ff32db9ec92594f87f5eba4e6ced9725d7619e9b749add7c00709d'
NB1 = ROOT/'runs/nb1_parent_context_v1/train/final_EMA.pt'
NB1_SHA = 'f0d6b9f82b30f7501874ad0af0f99a68016daba9a0279f62d2df8199f55b50b3'

OLD = ROOT/'reports/b0_nb1_class_routing_v1'          # routing round (read-only)
OLD_CFG = ROOT/'configs/b0_nb1_class_routing_v1/protocol.json'
OLD_CODE = ROOT/'scripts/b0_nb1_class_routing_v1'
OLD_RAW_NB1 = ROOT/'runs/b0_nb1_class_routing_v1/raw/NB1'
PP = ROOT/'reports/post_pilot_inference_audit_v1'
PPU = ROOT/'runs/post_pilot_inference_audit_v1'
PILOT_R = ROOT/'reports/full_train_lr_pilot_v1'
NB1R = ROOT/'reports/nb1_parent_context_v1'
GATES = ROOT/'scripts/skin_multicondition_v4/gates.py'
GATES_SHA = 'ded5c4642981d0903ac444663d9cbdf2c1d0c2eb97d61fbc74ad801aada0f002'

B0_CACHE_VAL = PILOT_R/'validation/B0/predictions.jsonl'
C1_CACHE_VAL = OLD/'predictions/predictions.jsonl'

NB1_CLASSES = [1, 2]
ROUTE = {k: ('NB1' if k in NB1_CLASSES else 'B0') for k in range(8)}
PROTECTED = [4, 6, 7]

# Plan section 3.3 table (checked against source artifacts in C1-01, never chosen by metric)
PLAN_THRESHOLDS = {
    'B0_deployed': [0.13427734375, 0.1370849609375, 0.20556640625, 0.25390625, 0.22265625, 0.259765625, 0.1949462890625, 0.052032470703125],
    'B0_valfit': [0.13427734375, 0.1370849609375, 0.20556640625, 0.25390625, 0.22265625, 0.259765625, 0.1949462890625, 0.05069732666015625],
    'C1_valfit': [0.139404296875, 0.368408203125, 0.32763671875, 0.2493896484375, 0.22265625, 0.2568359375, 0.1973876953125, 0.05103111267089844],
}
POLICIES = ['B0_deployed', 'B0_valfit', 'C1_valfit']
POLICY_MODEL = {'B0_deployed': 'B0', 'B0_valfit': 'B0', 'C1_valfit': 'C1'}

LIMITS = dict(GPU_seconds=3600, CPU_seconds=2*3600, artifact_GiB=3, reserve_GiB=15)
TASKS = [f'C1-{i:02}' for i in range(12)]
TASK_TITLES = ['preflight', 'candidate/threshold lock', 'data history audit + inventory', 'overlap + branch decision + cohort lock',
               'val reproduction + technical checks', 'protocol lock', 'cohort inference', 'scoring + gates', 'analysis + panel',
               'runtime/cost + package', 'conclusion', 'handoff']
USER_MODIFIED = ['README.md', 'api/demo.html', 'scripts/evaluation_v2/display_policy.py', 'scripts/phase2/tiered_pipeline.py', 'tests/test_api_tiered.py']


def storage():
    size = sum(p.stat().st_size for root in [RR, CR, UR, CODE] if root.exists() for p in root.rglob('*') if p.is_file())
    free = shutil.disk_usage(ROOT).free/2**30
    assert size/2**30 <= LIMITS['artifact_GiB'] and free >= LIMITS['reserve_GiB'], 'INCOMPLETE_RESOURCE disk'
    return dict(new_GiB=size/2**30, free_GiB=free)


def used(kind):
    p = RR/f'{kind}_sessions.json'
    return sum(r['seconds'] if 'seconds' in r else time.time()-r['start_unix'] for r in (read_json(p) if p.exists() else []))


ALLOWED_GPU_APPS = ('obs64.exe', 'obs-browser-page.exe', '[Insufficient Permissions]')


@contextmanager
def gpu_lock(run_id):
    """Shared project GPU lock (runs/skin_multicondition_v1/gpu.lock, transient). User display apps tolerated, never terminated."""
    import json
    import psutil
    from scripts.skin_multicondition_v1.common import RUNS
    q = command(['nvidia-smi', '--query-compute-apps=pid,process_name', '--format=csv,noheader'])
    assert q['exit_code'] == 0
    others = [l for l in q['stdout'].strip().splitlines() if l.strip() and not l.strip().endswith(ALLOWED_GPU_APPS)]
    if others:
        raise RuntimeError('GPU has other compute processes: '+str(others))
    path = RUNS/'gpu.lock'
    if path.exists():
        old = read_json(path)
        try:
            live = abs(psutil.Process(old['pid']).create_time()-old['process_created']) < .1
        except psutil.NoSuchProcess:
            live = False
        if live:
            raise RuntimeError(f'GPU lock is live: {old}')
        raise RuntimeError(f'Stale GPU lock present (not renamed by this round): {old}')
    owner = {'pid': os.getpid(), 'process_created': psutil.Process().create_time(), 'run_id': run_id, 'at': now(), 'coexisting_user_apps': q['stdout'].strip()}
    with path.open('x', encoding='utf-8') as f:
        json.dump(owner, f)
    try:
        yield owner
    finally:
        if path.exists() and read_json(path) == owner:
            path.unlink()


@contextmanager
def session(kind, name):
    import psutil
    storage()
    remain = LIMITS[kind.upper()+'_seconds']-used(kind)
    assert remain > 60, 'INCOMPLETE_RESOURCE '+kind
    with gpu_lock(VERSION+'_'+name) if kind == 'gpu' else nullcontext():
        p = RR/f'{kind}_sessions.json'
        rows = read_json(p) if p.exists() else []
        r = dict(name=name, pid=os.getpid(), create_time=psutil.Process().create_time(), at=now(), start_unix=time.time(), status='RUNNING')
        rows.append(r)
        write_json(p, rows)
        t = time.monotonic()
        try:
            yield t+remain
            r['status'] = 'COMPLETE'
        except BaseException as e:
            r['status'] = 'INTERRUPTED'
            r['error'] = repr(e)[:400]
            raise
        finally:
            r.update(seconds=time.monotonic()-t, end_at=now())
            write_json(p, rows)


def task(tid, status, evidence, reason=''):
    p = RR/'task_board.csv'
    if p.exists():
        rows = list(csv.DictReader(p.open(encoding='utf8')))
    else:
        rows = [dict(task=t, title=TASK_TITLES[i], status='TODO', started='', finished='', evidence='', reason='') for i, t in enumerate(TASKS)]
    r = rows[TASKS.index(tid)]
    if status == 'IN_PROGRESS' and not r['started']:
        r['started'] = now()
    if status in ('DONE', 'NOT_APPLICABLE', 'BLOCKED', 'INCOMPLETE_RESOURCE'):
        r['finished'] = now()
        r['started'] = r['started'] or r['finished']
    r.update(status=status, evidence=evidence, reason=reason)
    write_csv(p, rows, list(rows[0]))


def protected_check():
    d = read_json(RR/'protected_files.json')
    bad = [p for p, h in d['hashes'].items() if not Path(p).exists() or sha(p) != h]
    bad += [p for p, st in d.get('size_mtime', {}).items() if not Path(p).exists() or [Path(p).stat().st_size, Path(p).stat().st_mtime_ns] != st]
    assert not bad, 'PROTECTED FILE CHANGED: '+str(bad[:10])
    return dict(hashed=len(d['hashes']), size_mtime=len(d.get('size_mtime', {})))


def code_hashes():
    return {p.relative_to(ROOT).as_posix(): sha(p) for p in sorted(CODE.rglob('*.py')) if '__pycache__' not in p.parts}


def assert_locked():
    """Protocol and every code file hashed at C1-05 must be unchanged (files added later, e.g. report code, are allowed)."""
    lock = read_json(RR/'protocol_lock.json')
    assert sha(CR/'protocol.json') == lock['protocol_sha256'], 'protocol changed after lock'
    changed = [f for f, h in lock['code'].items() if not (ROOT/f).exists() or sha(ROOT/f) != h]
    assert not changed, f'locked code changed: {changed}'
    return lock


def quiet_ultralytics():
    import logging
    from ultralytics.utils import LOGGER

    class F(logging.Filter):
        def filter(self, record):
            return "'half' is deprecated" not in record.getMessage()
    LOGGER.addFilter(F())
