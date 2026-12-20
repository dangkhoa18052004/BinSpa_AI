"""Shared paths, budget ledger, task board and protected-file checks for NB1 (parent-balanced full + tile1920)."""
import csv
import hashlib
import json
import os
import shutil
import time
from contextlib import contextmanager, nullcontext

from scripts.skin_multicondition_v1.common import (ROOT, DATA, LABELS, Path, now, sha, read_json, read_jsonl,
                                                   write_json, write_csv, jsonl, command, gpu_lock)

VERSION = 'nb1_parent_context_v1'
RN = ROOT/'reports'/VERSION
CN = ROOT/'configs'/VERSION
UN = ROOT/'runs'/VERSION
CODE = ROOT/'scripts'/VERSION
TESTS = ROOT/'tests'/VERSION
PRETRAINED = ROOT/'models/phase1/pretrained/yolo26s.pt'
PRETRAINED_SHA = '646f8bc3fe0a656803d95c294f7852321748cb29d13466a1af8862e2db384a1b'
B0 = ROOT/'models/candidates/skin_multicondition_v1_rr1/detector.pt'
B0_SHA = 'fcf6a55130ff32db9ec92594f87f5eba4e6ced9725d7619e9b749add7c00709d'
PP = ROOT/'reports/post_pilot_inference_audit_v1'
PILOT_R = ROOT/'reports/full_train_lr_pilot_v1'
FOLDS = ROOT/'reports/skin_multicondition_v3_1/fold_manifest.json'
PROTECTED = [4, 6, 7]
THRESHOLDS = [.13427734375, .1370849609375, .20556640625, .25390625, .22265625, .259765625, .1949462890625, .052032470703125]
LIMITS = dict(GPU_seconds=4*3600, CPU_seconds=4*3600, artifact_GiB=6, reserve_GiB=15)
SEED = 2026
EPOCHS = 60
SLOTS = 4  # 1 full + 3 context per parent per epoch
MICRO = 2
ACCUM = 4
TASKS = [f'NB1-{i:02}' for i in range(12)]


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def storage():
    size = sum(p.stat().st_size for root in [RN, CN, UN, CODE, TESTS] if root.exists() for p in root.rglob('*') if p.is_file())
    free = shutil.disk_usage(ROOT).free/2**30
    assert size/2**30 <= LIMITS['artifact_GiB'] and free >= LIMITS['reserve_GiB'], f'INCOMPLETE_RESOURCE disk new={size/2**30:.3f}GiB free={free:.1f}GiB'
    return dict(new_GiB=size/2**30, free_GiB=free)


def used(kind):
    p = RN/f'{kind}_sessions.json'
    return sum(r['seconds'] if 'seconds' in r else time.time()-r['start_unix'] for r in (read_json(p) if p.exists() else []))


@contextmanager
def session(kind, name):
    """Elapsed compute-session ledger (never reset). Each GPU session must run in its own process (shared lock sees own CUDA context)."""
    import psutil
    storage()
    remain = LIMITS[kind.upper()+'_seconds']-used(kind)
    assert remain > 60, 'INCOMPLETE_BUDGET '+kind
    wait0 = time.time()
    with gpu_lock(VERSION+'_'+name) if kind == 'gpu' else nullcontext():
        p = RN/f'{kind}_sessions.json'
        rows = read_json(p) if p.exists() else []
        r = dict(name=name, pid=os.getpid(), create_time=psutil.Process().create_time(), at=now(), start_unix=time.time(), lock_wait_s=time.time()-wait0, status='RUNNING')
        rows.append(r)
        write_json(p, rows)
        t = time.monotonic()
        try:
            yield t+remain
            r['status'] = 'COMPLETE'
        except BaseException as e:
            r['status'] = 'INTERRUPTED'
            r['error'] = repr(e)[:500]
            raise
        finally:
            r.update(seconds=time.monotonic()-t, end_at=now())
            write_json(p, rows)


def task(tid, status, evidence):
    p = RN/'task_board.csv'
    rows = list(csv.DictReader(p.open(encoding='utf8'))) if p.exists() else [dict(task=t, status='TODO', evidence='', at=now()) for t in TASKS]
    rows[TASKS.index(tid)].update(status=status, evidence=evidence, at=now())
    write_csv(p, rows, list(rows[0]))


def protected_check():
    d = read_json(RN/'protected_files.json')
    bad = [p for p, h in d['hashes'].items() if not Path(p).exists() or sha(p) != h]
    bad += [p for p, st in d.get('size_mtime', {}).items() if not Path(p).exists() or [Path(p).stat().st_size, Path(p).stat().st_mtime_ns] != st]
    assert not bad, 'PROTECTED FILE CHANGED: '+str(bad[:10])
    return dict(hashed=len(d['hashes']), size_mtime=len(d.get('size_mtime', {})))


def code_hashes():
    files = sorted(p for base in [CODE, TESTS] if base.exists() for p in base.rglob('*.py') if '__pycache__' not in p.parts)
    return {p.relative_to(ROOT).as_posix(): sha(p) for p in files}


def quiet_ultralytics():
    import logging
    from ultralytics.utils import LOGGER

    class LegacyHalfFilter(logging.Filter):
        def filter(self, record):
            return "'half' is deprecated" not in record.getMessage()
    LOGGER.addFilter(LegacyHalfFilter())
