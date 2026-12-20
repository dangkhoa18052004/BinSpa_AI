"""c3_rf_lr_ab_v1: paths, budgets, ledgers and guards. Does not import torch."""
import hashlib
import json
import os
import shutil
import time
from contextlib import contextmanager
from scripts.skin_multicondition_v1.common import ROOT, DATA, LABELS, Path, now, sha, read_json, read_jsonl, write_json, write_csv, jsonl

VERSION = 'c3_rf_lr_ab_v1'
CF, RF, UF, CODE = [ROOT/x/VERSION for x in ('configs', 'reports', 'runs', 'scripts')]
PLAN = ROOT/'docs/AGENT_EXPERIMENT_PLAN_C3_RF_LR_AB_V1.md'
NB2_CF = ROOT/'configs/nb2_rfdetr_context_v1'
A_RUN = ROOT/'runs/nb2_rfdetr_context_v1/continuation_01'
A_REP = ROOT/'reports/nb2_rfdetr_context_v1/continuation_01'
A_CKPT = A_RUN/'train/final_EMA.pt'
A_CKPT_SHA = '4663ffab4c4a00e63049707071a926d1d929d1a56f2c0996892082a96e8a07c6'
A_STEPS = A_RUN/'train/steps.jsonl'
A_VAL_RAW = A_RUN/'raw/NB2'
A_TRAIN_RAW = ROOT/'runs/c3_rf_train_val_measure_v1/raw/NB2_train'
OLD_C3 = ROOT/'reports/c3_inference_policy_v1'
SEEDS_REP = ROOT/'reports/c3_s1t1_seed_stability_v1/continuation_01'
INIT = ROOT/'models/skin_multicondition_v1/pretrained/rf-detr-small.pth'
INIT_SHA = 'd81979a9213a2109345158ce9232668df4c1ae52e9b8db3f2ec0a8cbad959b33'
INIT_STATE_SHA = '4261cc5b7f082cb8d10e7471482a94d98ef874e8aa87677238de7b731766ee7a'
FOLDS = ROOT/'reports/skin_multicondition_v3_1/fold_manifest.json'
VAL38_DROP = [155, 86]
LIMITS = dict(GPU_wall_seconds=43200, CPU_wall_seconds=3*3600, artifact_bytes=8*2**30, reserve_bytes=15*2**30)
TOTAL_CALLS, TOTAL_INPUTS, INPUTS_PER_EPOCH = 5700, 45600, 760


def digest(v):
    return hashlib.sha256(json.dumps(v, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def storage():
    n = sum(p.stat().st_size for d in (CF, RF, UF, CODE) if d.exists() for p in d.rglob('*') if p.is_file())
    free = shutil.disk_usage(ROOT).free
    assert n <= LIMITS['artifact_bytes'], 'RESOURCE_STOP: artifact budget 8GiB'
    assert free >= LIMITS['reserve_bytes'], 'RESOURCE_STOP: free-space reserve 15GiB'
    return dict(new_bytes=n, free_bytes=free)


def protected_check():
    p = RF/'protected_files.json'
    if not p.exists():
        return dict(status='NOT_YET_RECORDED')
    bad = [k for k, h in read_json(p)['hashes'].items() if sha(ROOT/k) != h]
    assert not bad, f'protected input changed: {bad[:8]}'
    return dict(status='UNCHANGED', files=len(read_json(p)['hashes']))


def protocol_check():
    lock = read_json(RF/'PROTOCOL.sha256.json')
    assert lock['sha256'] == sha(CF/'PROTOCOL.json'), 'protocol changed after lock'
    for p, h in lock['locked_files'].items():
        assert sha(ROOT/p) == h, f'locked file changed: {p}'
    return lock


def ledger_used(kind):
    led = RF/f'{kind}_phase_ledger.json'
    return sum(r.get('wall_seconds', 0) for r in read_json(led)) if led.exists() else 0.


@contextmanager
def session(name, kind):
    """kind in {'CPU','GPU'}: elapsed wall per phase (not core-hours). GPU phases include their host CPU work."""
    RF.mkdir(parents=True, exist_ok=True)
    led = RF/f'{kind}_phase_ledger.json'
    rows = read_json(led) if led.exists() else []
    cap = LIMITS[f'{kind}_wall_seconds']; used = sum(r.get('wall_seconds', 0) for r in rows)
    assert used < cap, f'RESOURCE_STOP: {kind} wall budget'
    t = time.perf_counter(); ct = time.process_time(); row = dict(name=name, at=now(), status='RUNNING', pid=os.getpid()); rows.append(row)
    write_json(led, rows)

    def check(margin=0):
        assert used+time.perf_counter()-t < cap-margin, f'RESOURCE_STOP: {kind} wall budget'
        return storage()
    try:
        protected_check(); yield check; protected_check(); row['status'] = 'COMPLETE'
    except BaseException as ex:
        row.update(status='FAILED', error=repr(ex)); raise
    finally:
        row.update(wall_seconds=time.perf_counter()-t, CPU_process_seconds=time.process_time()-ct, finished_at=now(),
                   cuda_visible=os.environ.get('CUDA_VISIBLE_DEVICES'))
        rows = read_json(led) if led.exists() else rows
        rows = [r for r in rows if not (r.get('pid') == row['pid'] and r.get('name') == name and r.get('status') == 'RUNNING')] + [row]
        write_json(led, rows)


def write_once(path, value):
    path = Path(path)
    assert not path.exists(), f'refusing to overwrite {path}'
    write_json(path, value)
