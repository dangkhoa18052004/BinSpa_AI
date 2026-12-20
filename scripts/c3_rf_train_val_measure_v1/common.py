"""c3_rf_train_val_measure_v1: paths, budgets, ledgers, guards. Does NOT import torch (GPU and CPU scripts share it)."""
import os
import hashlib
import json
import shutil
import time
from contextlib import contextmanager
from scripts.skin_multicondition_v1.common import ROOT, DATA, LABELS, Path, now, sha, read_json, read_jsonl, write_json, write_csv, jsonl

VERSION = 'c3_rf_train_val_measure_v1'
CF, RF, UF, CODE = [ROOT/x/VERSION for x in ('configs', 'reports', 'runs', 'scripts')]
PLAN = ROOT/'docs/AGENT_MEASUREMENT_PLAN_C3_RF_TRAIN_VAL_V1.md'
NBR = ROOT/'reports/nb2_rfdetr_context_v1/continuation_01'
CKPT = ROOT/'runs/nb2_rfdetr_context_v1/continuation_01/train/final_EMA.pt'
VAL_RAW = ROOT/'runs/nb2_rfdetr_context_v1/continuation_01/raw/NB2'
TRAIN_RAW = UF/'raw/NB2_train'
LB_RAW = UF/'raw/NB2_train_letterbox'
QA_RAW = UF/'raw/QA_val'
T_RF_PATH = NBR/'threshold_search/NB2_detector_full/result.json'
POOL = ROOT/'configs/nb2_rfdetr_context_v1/pool_manifest.jsonl'
VPOOL = ROOT/'reports/skin_multicondition_v4/virtual_pool.jsonl'
FOLDS = ROOT/'reports/skin_multicondition_v3_1/fold_manifest.json'
RF_CLASSES = [0, 1, 2, 3, 5, 6, 7]
SIZES = ['lt8px', '8_16px', '16_32px', 'ge32px']
VAL38_DROP = [155, 86]
LIMITS = dict(GPU_wall_seconds=3600, CPU_wall_seconds=3*3600, artifact_bytes=2**30, reserve_bytes=15*2**30)


def digest(v):
    return hashlib.sha256(json.dumps(v, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def storage():
    n = sum(p.stat().st_size for d in (CF, RF, UF, CODE) if d.exists() for p in d.rglob('*') if p.is_file())
    free = shutil.disk_usage(ROOT).free
    assert n <= LIMITS['artifact_bytes'], 'RESOURCE_NOT_READY: artifact 1GiB'
    assert free >= LIMITS['reserve_bytes'], 'RESOURCE_NOT_READY: reserve 15GiB'
    return dict(new_bytes=n, free_bytes=free)


def protected_check():
    p = RF/'protected_files.json'
    if not p.exists():
        return dict(status='NOT_YET_RECORDED')
    bad = [k for k, h in read_json(p)['hashes'].items() if sha(ROOT/k) != h]
    assert not bad, f'protected input changed: {bad[:8]}'
    return dict(status='UNCHANGED', files=len(read_json(p)['hashes']))


def write_once(path, value):
    path = Path(path)
    assert not path.exists(), f'refusing to overwrite {path}'
    write_json(path, value)


@contextmanager
def session(name, kind):
    """kind in {'CPU','GPU'}: elapsed wall ledger per phase (not core-hours)."""
    RF.mkdir(parents=True, exist_ok=True)
    led = RF/f'{kind}_phase_ledger.json'
    rows = read_json(led) if led.exists() else []
    cap = LIMITS[f'{kind}_wall_seconds']; used = sum(r.get('wall_seconds', 0) for r in rows)
    assert used < cap, f'RESOURCE_NOT_READY: {kind} wall budget'
    t = time.perf_counter(); ct = time.process_time(); row = dict(name=name, at=now(), status='RUNNING'); rows.append(row)

    def check(margin=0):
        assert used+time.perf_counter()-t < cap-margin, f'RESOURCE_NOT_READY: {kind} wall budget'
        storage()
    try:
        protected_check(); yield check; protected_check(); row['status'] = 'COMPLETE'
    except BaseException as ex:
        row.update(status='FAILED', error=repr(ex)); raise
    finally:
        row.update(wall_seconds=time.perf_counter()-t, CPU_process_seconds=time.process_time()-ct, finished_at=now(),
                   cuda_visible=os.environ.get('CUDA_VISIBLE_DEVICES'))
        write_json(led, rows)
