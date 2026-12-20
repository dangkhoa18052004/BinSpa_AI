"""c2_operating_point_audit_v1: paths, inputs, IO helpers, CPU ledger, lock check.
CPU only. Writes only under reports/configs/scripts c2_operating_point_audit_v1. Older modules imported for pure functions only."""
import hashlib
import json
import os
import shutil
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
VERSION = 'c2_operating_point_audit_v1'
RF = ROOT/'reports'/VERSION
CF = ROOT/'configs'/VERSION
CODE = ROOT/'scripts'/VERSION
PROTOCOL = CF/'protocol.json'
LOCK = RF/'protocol_lock.json'

LABELS = ['closed_comedo', 'open_comedo', 'papule', 'pustule', 'nodule', 'melasma', 'atrophic_scar', 'hypertrophic_scar']
FT2_CLASSES = [0, 1, 2, 3, 5, 6]
HYP = 7
SEEDS = [42, 43, 44]
ARMS = ['A', 'B']
CELLS = [f'{a}{s}' for a in ARMS for s in SEEDS]
SYSTEMS = [f'C2-{c}' for c in CELLS]
S3_DROP = [155, 86]
EPS = 1e-12

DATA = ROOT/'datasets/skin_multicondition_v1'
VAL = DATA/'coco/val.json'
FOLDS = ROOT/'reports/skin_multicondition_v3_1/fold_manifest.json'
AB = ROOT/'runs/c2_b0_context_ab_v1'
ABR = ROOT/'reports/c2_b0_context_ab_v1'
B0_REC = ROOT/'reports/full_train_lr_pilot_v1/validation/B0/predictions.jsonl'
C2_REC = ROOT/'reports/c2_ft2_b0_routing_v1/predictions/predictions.jsonl'
B0_RAW = ROOT/'runs/post_pilot_inference_audit_v1/P1/B0'
FT2_RAW = ROOT/'runs/c2_ft2_b0_routing_v1/raw/FT2'
THR_DIRS = {'B0': (ROOT/'reports/post_pilot_inference_audit_v1/threshold_search', 'B0_P0'),
            'C2': (ROOT/'reports/c2_ft2_b0_routing_v1/threshold_search', 'C2')}
for _n in CELLS+SYSTEMS:
    THR_DIRS[_n] = (ABR/'threshold_search', _n)
USER_MODIFIED = ['README.md', 'api/demo.html', 'scripts/evaluation_v2/display_policy.py', 'scripts/phase2/tiered_pipeline.py', 'tests/test_api_tiered.py']
LIMITS = dict(CPU_seconds=2*3600, artifact_GiB=1.0)


def now():
    return time.strftime('%Y-%m-%dT%H:%M:%S%z')


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def digest(v):
    return hashlib.sha256(json.dumps(v, sort_keys=True, separators=(',', ':'), default=str).encode()).hexdigest()


def read_json(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))


def read_jsonl(p):
    return [json.loads(l) for l in Path(p).read_text(encoding='utf-8').splitlines() if l.strip()]


def _default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


def write_json(p, d):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(d, indent=2, ensure_ascii=False, default=_default), encoding='utf-8')
    tmp.replace(p)


def write_csv(p, rows, keys=None):
    import csv
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    keys = keys or list(dict.fromkeys(k for r in rows for k in r))
    with open(p, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def rel(p):
    return str(Path(p).absolute().relative_to(ROOT)).replace('\\', '/')


def strip_rec(recs):
    return [dict(r, predictions=[{a: b for a, b in p.items() if a != 'source'} for p in r['predictions']]) for r in recs]


def records(name):
    if name == 'B0':
        return read_jsonl(B0_REC)
    if name == 'C2':
        return strip_rec(read_jsonl(C2_REC))
    if name.startswith('C2-'):
        return read_jsonl(AB/'predictions'/name/'system.jsonl')
    return read_jsonl(AB/'predictions'/name/'detector.jsonl')


def record_path(name):
    if name == 'B0':
        return B0_REC
    if name == 'C2':
        return C2_REC
    if name.startswith('C2-'):
        return AB/'predictions'/name/'system.jsonl'
    return AB/'predictions'/name/'detector.jsonl'


def folds():
    return read_json(FOLDS)['folds']


def fold_results(name):
    d, pre = THR_DIRS[name]
    return {f['name']: read_json(d/f"{pre}_{f['name']}/result.json") for f in folds()}


def merged_held(name):
    """Per image: thresholds of the fold in which the image is held (locked result.json files)."""
    res = fold_results(name)
    held, fold_of = {}, {}
    for f in folds():
        r = res[f['name']]
        assert sorted(r['held_ids']) == sorted(f['held_ids']) and sorted(r['fit_ids']) == sorted(f['fit_ids']), (name, f['name'])
        assert not set(r['fit_ids']) & set(r['held_ids'])
        for iid in f['held_ids']:
            held[iid], fold_of[iid] = r['thresholds'], f['name']
    return held, fold_of


def ge(x, t):
    return x is not None and x >= t-EPS


def le(x, t):
    return x is not None and x <= t+EPS


def pos(x):
    return x is not None and x > EPS


# ------------------------------------------------------------------ lock
def assert_locked():
    lock = read_json(LOCK)
    assert lock['status'] == 'LOCKED'
    assert sha(PROTOCOL) == lock['protocol_sha256'], 'protocol changed after lock'
    for f, h in lock['code'].items():
        assert sha(ROOT/f) == h, f'locked code changed: {f}'
    return lock


# ------------------------------------------------------------------ CPU ledger / storage
def storage():
    size = sum(p.stat().st_size for r in [RF, CF, CODE] if r.exists() for p in r.rglob('*') if p.is_file())
    return dict(new_GiB=size/2**30, free_GiB=shutil.disk_usage(ROOT).free/2**30, ok=size/2**30 <= LIMITS['artifact_GiB'])


def used_cpu():
    p = RF/'cpu_sessions.json'
    if not p.exists():
        return 0.
    return sum(r['seconds'] if r.get('seconds') is not None else 0. for r in read_json(p))


@contextmanager
def session(name):
    st = storage()
    if not st['ok']:
        raise RuntimeError(f'artifact budget exceeded {st}')
    if used_cpu() > LIMITS['CPU_seconds']:
        raise RuntimeError('CPU budget exhausted')
    p = RF/'cpu_sessions.json'
    rows = read_json(p) if p.exists() else []
    rows.append(dict(name=name, at=now(), seconds=None, status='RUNNING', pid=os.getpid()))
    write_json(p, rows)
    idx = len(rows)-1
    t = time.monotonic()
    status, err = 'COMPLETE', ''
    try:
        yield
    except BaseException as e:
        status, err = 'INTERRUPTED', repr(e)[:400]
        raise
    finally:
        rows = read_json(p)
        rows[idx].update(seconds=time.monotonic()-t, end_at=now(), status=status, error=err)
        write_json(p, rows)


# ------------------------------------------------------------------ cached Cache objects (pure; built from records)
_CACHE = {}


def cache_of(name, coco):
    from scripts.skin_multicondition_v4.cache import Cache
    if name not in _CACHE:
        _CACHE[name] = Cache(coco, records(name))
    return _CACHE[name]


def flat(m):
    d = dict(TP=m['TP'], FP=m['FP'], FN=m['FN'], GT=m['GT'], images=m['images'], recall=m['recall'], tiny_recall=m['small_recall'],
             precision=m['precision'], FP_per_image=m['FP_per_image'])
    for k, c in enumerate(m['per_class']):
        lab = LABELS[k]
        d.update({f'TP_{lab}': c['TP'], f'FP_{lab}': c['FP'], f'FN_{lab}': c['FN'], f'GT_{lab}': c['GT'], f'recall_{lab}': c['recall'],
                  f'precision_{lab}': c['precision'] if c['TP']+c['FP'] else None})
    return d
