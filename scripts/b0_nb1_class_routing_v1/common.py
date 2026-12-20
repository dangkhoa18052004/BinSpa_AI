"""B0 + NB1 class-routing system (development evaluation). Paths, ledger, task board, routing constants."""
import csv
import os
import shutil
import time
from contextlib import contextmanager, nullcontext
from scripts.skin_multicondition_v1.common import (ROOT, DATA, LABELS, Path, now, sha, read_json, read_jsonl,
                                                   write_json, write_csv, jsonl, command, gpu_lock)

VERSION = 'b0_nb1_class_routing_v1'
RR = ROOT/'reports'/VERSION
CR = ROOT/'configs'/VERSION
UR = ROOT/'runs'/VERSION
CODE = ROOT/'scripts'/VERSION
B0 = ROOT/'models/candidates/skin_multicondition_v1_rr1/detector.pt'
B0_SHA = 'fcf6a55130ff32db9ec92594f87f5eba4e6ced9725d7619e9b749add7c00709d'
NB1 = ROOT/'runs/nb1_parent_context_v1/train/final_EMA.pt'
NB1_SHA = 'f0d6b9f82b30f7501874ad0af0f99a68016daba9a0279f62d2df8199f55b50b3'
NB1R = ROOT/'reports/nb1_parent_context_v1'
PP = ROOT/'reports/post_pilot_inference_audit_v1'
PPU = ROOT/'runs/post_pilot_inference_audit_v1'
PILOT_R = ROOT/'reports/full_train_lr_pilot_v1'
FOLDS = ROOT/'reports/skin_multicondition_v3_1/fold_manifest.json'
PROTECTED = [4, 6, 7]
THRESHOLDS = [.13427734375, .1370849609375, .20556640625, .25390625, .22265625, .259765625, .1949462890625, .052032470703125]
NB1_CLASSES = [1, 2]               # open_comedo, papule
B0_CLASSES = [0, 3, 4, 5, 6, 7]    # closed_comedo, pustule, nodule, melasma, atrophic_scar, hypertrophic_scar
ROUTE = {k: ('NB1' if k in NB1_CLASSES else 'B0') for k in range(8)}
LIMITS = dict(GPU_seconds=3600, CPU_seconds=2*3600, artifact_GiB=3, reserve_GiB=15)
TASKS = [f'R-{i:02}' for i in range(8)]


def storage():
    size = sum(p.stat().st_size for root in [RR, CR, UR, CODE] if root.exists() for p in root.rglob('*') if p.is_file())
    free = shutil.disk_usage(ROOT).free/2**30
    assert size/2**30 <= LIMITS['artifact_GiB'] and free >= LIMITS['reserve_GiB'], 'INCOMPLETE_RESOURCE disk'
    return dict(new_GiB=size/2**30, free_GiB=free)


def used(kind):
    p = RR/f'{kind}_sessions.json'
    return sum(r['seconds'] if 'seconds' in r else time.time()-r['start_unix'] for r in (read_json(p) if p.exists() else []))


ALLOWED_GPU_APPS = ('obs64.exe', 'obs-browser-page.exe', '[Insufficient Permissions]')  # user display/capture apps (OBS, dwm); never terminated


@contextmanager
def tolerant_gpu_lock(run_id):
    """Same lock file/PID semantics as the shared gpu_lock, but tolerates the user's display/capture apps; any other compute app blocks."""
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
        path.rename(RUNS/f'gpu.stale.{time.strftime("%Y%m%dT%H%M%S")}.json')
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
    assert remain > 60, 'INCOMPLETE_BUDGET '+kind
    with tolerant_gpu_lock(VERSION+'_'+name) if kind == 'gpu' else nullcontext():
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


def task(tid, status, evidence):
    p = RR/'task_board.csv'
    rows = list(csv.DictReader(p.open(encoding='utf8'))) if p.exists() else [dict(task=t, status='TODO', evidence='', at=now()) for t in TASKS]
    rows[TASKS.index(tid)].update(status=status, evidence=evidence, at=now())
    write_csv(p, rows, list(rows[0]))


def protected_check():
    d = read_json(RR/'protected_files.json')
    bad = [p for p, h in d['hashes'].items() if not Path(p).exists() or sha(p) != h]
    bad += [p for p, st in d.get('size_mtime', {}).items() if not Path(p).exists() or [Path(p).stat().st_size, Path(p).stat().st_mtime_ns] != st]
    assert not bad, 'PROTECTED FILE CHANGED: '+str(bad[:10])
    return dict(hashed=len(d['hashes']), size_mtime=len(d.get('size_mtime', {})))


def code_hashes():
    return {p.relative_to(ROOT).as_posix(): sha(p) for p in sorted(CODE.rglob('*.py')) if '__pycache__' not in p.parts}


def quiet_ultralytics():
    import logging
    from ultralytics.utils import LOGGER

    class F(logging.Filter):
        def filter(self, record):
            return "'half' is deprecated" not in record.getMessage()
    LOGGER.addFilter(F())
