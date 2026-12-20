"""c3_recall_precision_audit_v1: shared paths, budgets and guards (CPU only, cache only).

Import this module FIRST in every stage script: it hides GPUs before torch is imported
and forbids checkpoint loading. Historical modules are imported read-only for helpers;
no historical main() is executed and no historical namespace is written.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'  # '' does NOT hide the GPU on this Windows/torch build (checked)
os.environ.setdefault('OMP_NUM_THREADS', '4')
os.environ.setdefault('MKL_NUM_THREADS', '4')
import hashlib
import json
import shutil
import time
from contextlib import contextmanager
from scripts.skin_multicondition_v1.common import ROOT, DATA, LABELS, Path, now, sha, read_json, read_jsonl, write_json, write_csv, jsonl
import torch
torch.set_num_threads(4)
assert not torch.cuda.is_available(), 'GPU must be hidden'  # initializes CUDA state now; later env edits by historical imports cannot re-enable it


def _forbidden(*a, **k):
    raise RuntimeError('checkpoint loading forbidden in CPU cache audit')


torch.load = _forbidden

VERSION = 'c3_recall_precision_audit_v1'
CF, RF, CODE = [ROOT/x/VERSION for x in ('configs', 'reports', 'scripts')]
PLAN = ROOT/'docs/AGENT_DEVELOPMENT_PLAN_C3_RECALL_PRECISION_V1.md'
CONT = ROOT/'reports/c3_s1t1_seed_stability_v1/continuation_01'
OLD = ROOT/'reports/c3_inference_policy_v1'
FOLDS = ROOT/'reports/skin_multicondition_v3_1/fold_manifest.json'
SEEDS = [2026, 43, 44]
RAW = {2026: ROOT/'runs/nb2_rfdetr_context_v1/continuation_01/raw/NB2',
       43: ROOT/'runs/c3_s1t1_seed_stability_v1/continuation_01/seed43/raw/NB2',
       44: ROOT/'runs/c3_s1t1_seed_stability_v1/continuation_01/seed44/raw/NB2'}
B0_RAW = ROOT/'runs/post_pilot_inference_audit_v1/P1/B0'  # same loader as continuation (load_raw('B0'), P0 prefix n0_pred)
VAL38_DROP = [155, 86]
RF_CLASSES = [0, 1, 2, 3, 5, 6, 7]
SIZES = ['lt8px', '8_16px', '16_32px', 'ge32px']
EPS = 1e-12
LIMITS = dict(CPU_wall_seconds=3*3600, artifact_bytes=2*2**30, reserve_bytes=15*2**30, GPU_seconds=0)
LEDGER = RF/'cpu_phase_ledger.json'


def digest(v):
    return hashlib.sha256(json.dumps(v, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def storage():
    n = sum(p.stat().st_size for d in (CF, RF, CODE) if d.exists() for p in d.rglob('*') if p.is_file())
    free = shutil.disk_usage(ROOT).free
    assert n <= LIMITS['artifact_bytes'], 'RESOURCE_NOT_READY: artifact 2GiB'
    assert free >= LIMITS['reserve_bytes'], 'RESOURCE_NOT_READY: reserve 15GiB'
    return dict(new_bytes=n, free_bytes=free)


def protected_check():
    p = RF/'protected_files.json'
    if not p.exists():
        return dict(status='NOT_YET_RECORDED')
    hh = read_json(p)['hashes']
    bad = [k for k, h in hh.items() if sha(ROOT/k) != h]
    assert not bad, f'protected input changed: {bad[:8]}'
    return dict(status='UNCHANGED', files=len(hh))


@contextmanager
def session(name):
    """Elapsed-wall ledger of the CPU phase (not summed core-hours)."""
    RF.mkdir(parents=True, exist_ok=True)
    rows = read_json(LEDGER) if LEDGER.exists() else []
    used = sum(r.get('wall_seconds', 0) for r in rows)
    assert used < LIMITS['CPU_wall_seconds'], 'RESOURCE_NOT_READY: CPU wall 3h'
    t = time.perf_counter(); ct = time.process_time()
    row = dict(name=name, at=now(), status='RUNNING'); rows.append(row)

    def check():
        assert used+time.perf_counter()-t < LIMITS['CPU_wall_seconds'], 'RESOURCE_NOT_READY: CPU wall 3h'
        storage()
    try:
        protected_check()
        yield check
        protected_check()
        row['status'] = 'COMPLETE'
    except BaseException as ex:
        row.update(status='FAILED', error=repr(ex)); raise
    finally:
        row.update(wall_seconds=time.perf_counter()-t, CPU_process_seconds=time.process_time()-ct, finished_at=now(),
                   cuda_visible=os.environ.get('CUDA_VISIBLE_DEVICES'), torch_cuda_available=torch.cuda.is_available())
        write_json(LEDGER, rows)


def write_once(path, value):
    """Never overwrite a COMPLETE artifact."""
    path = Path(path)
    assert not path.exists(), f'refusing to overwrite {path}'
    write_json(path, value)
