"""c2_b0_context_ab_v1: paths, locked inputs, IO helpers, budget ledger (GPU/CPU), storage guard, protected snapshot.
Writes only under configs/reports/runs/scripts c2_b0_context_ab_v1 (plus the shared transient GPU lock file used by every
earlier round). Older modules are imported for pure functions only."""
import hashlib
import json
import os
import shutil
import time
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
VERSION = 'c2_b0_context_ab_v1'
RF = ROOT/'reports'/VERSION
CF = ROOT/'configs'/VERSION
UF = ROOT/'runs'/VERSION
CODE = ROOT/'scripts'/VERSION
PROTOCOL = CF/'protocol.json'
AMENDMENT = RF/'AMENDMENT.md'
LOCK = RF/'protocol_lock.json'

LABELS = ['closed_comedo', 'open_comedo', 'papule', 'pustule', 'nodule', 'melasma', 'atrophic_scar', 'hypertrophic_scar']
TARGET = [4, 7]
FT2_CLASSES = [0, 1, 2, 3, 5, 6]
DATA = ROOT/'datasets/skin_multicondition_v1'
VAL = DATA/'coco/val.json'
TRAIN = DATA/'coco/train.json'
FOLDS = ROOT/'reports/skin_multicondition_v3_1/fold_manifest.json'

B0 = ROOT/'models/candidates/skin_multicondition_v1_rr1/detector.pt'
B0_SHA = 'fcf6a55130ff32db9ec92594f87f5eba4e6ced9725d7619e9b749add7c00709d'
RR_DIR = DATA/'recall_recovery_v1'
RR_POOL = RR_DIR/'manifest.jsonl'
RR_POOL_SHA = '0772e1523b987b976dc56f9ae27cb233af3c6fbaa78a75b9a48e64ab7674a9ba'
FT2_POOL = ROOT/'configs/ft2_shifted_context_v1/pool_manifest.jsonl'
DESIGN = ROOT/'configs/c2_post_lineage_development_v1/ab_design_lock.json'
B0_RAW = ROOT/'runs/post_pilot_inference_audit_v1/P1/B0'
FT2_RAW = ROOT/'runs/c2_ft2_b0_routing_v1/raw/FT2'
B0_REC = ROOT/'reports/full_train_lr_pilot_v1/validation/B0/predictions.jsonl'
C2_REC = ROOT/'reports/c2_ft2_b0_routing_v1/predictions/predictions.jsonl'
B0_THR = (ROOT/'reports/post_pilot_inference_audit_v1/threshold_search', 'B0_P0')
C2_THR = (ROOT/'reports/c2_ft2_b0_routing_v1/threshold_search', 'C2')
DEPLOYED_THRESHOLDS = [.13427734375, .1370849609375, .20556640625, .25390625, .22265625, .259765625, .1949462890625, .052032470703125]

SEEDS = [42, 43, 44]
ARMS = ['A', 'B']
ORDER = ['A42', 'B42', 'B43', 'A43', 'A44', 'B44']
EPOCHS = 30
UPDATES = 1425
SUBSETS = {'S0': [], 'S3': [155, 86]}

USER_MODIFIED = ['README.md', 'api/demo.html', 'scripts/evaluation_v2/display_policy.py', 'scripts/phase2/tiered_pipeline.py', 'tests/test_api_tiered.py']
LIMITS = dict(GPU_seconds=6*3600, CPU_seconds=2*3600, artifact_GiB=5.0, reserve_GiB=15.0)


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


def write_json(p, d):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(d, indent=2, ensure_ascii=False, default=float), encoding='utf-8')
    tmp.replace(p)


def jsonl(p, rows):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(''.join(json.dumps(r, ensure_ascii=False, default=float)+'\n' for r in rows), encoding='utf-8')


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


def run_id(cell):
    return f'{VERSION}_{cell}'


def run_dir(cell):
    return UF/'train'/run_id(cell)


# ------------------------------------------------------------------ protected snapshot
def protected_files():
    files = [B0, RR_POOL, FT2_POOL, DESIGN, VAL, TRAIN, FOLDS, B0_REC, C2_REC,
             ROOT/'configs/c2_post_lineage_development_v1/protocol.json',
             ROOT/'scripts/skin_multicondition_v1/train_recovery.py', ROOT/'scripts/skin_multicondition_v1/adapters/yolo.py',
             ROOT/'scripts/skin_multicondition_v1/evaluation/evaluator.py', ROOT/'scripts/c2_ft2_b0_routing_v1/route.py',
             ROOT/'scripts/post_pilot_inference_audit_v1/engine.py', ROOT/'scripts/full_train_lr_pilot_v1/search.py',
             ROOT/'scripts/skin_multicondition_v4/cache.py', ROOT/'scripts/skin_multicondition_v4/gates.py',
             ROOT/'configs/skin_multicondition_v1/benchmark.yaml', ROOT/'configs/skin_multicondition_v1/recall_recovery_finetune_v1.json',
             RR_DIR/'labels/train.cache', DATA/'yolo/labels/val.cache', DATA/'yolo/labels/train.cache',
             ROOT/'api/server.py']
    for d, pre in (B0_THR, C2_THR):
        files += [d/f'{pre}_full/result.json'] + [d/f'{pre}_logo_{i}/result.json' for i in range(8)]
    return [f for f in files if Path(f).exists()]


def dir_listing_digest(d):
    """Names+sizes+mtimes of every file below d (RR pool lives behind a junction on C:)."""
    rows = sorted((str(p.relative_to(d)), p.stat().st_size, int(p.stat().st_mtime)) for p in Path(d).rglob('*') if p.is_file())
    return dict(files=len(rows), digest=digest(rows))


def protected_snapshot():
    return dict(files={rel(p): sha(p) for p in protected_files()},
                user_modified={p: sha(ROOT/p) for p in USER_MODIFIED},
                rr_pool_dir=dir_listing_digest(RR_DIR),
                yolo_labels_dir=dir_listing_digest(DATA/'yolo/labels'),
                b0_raw_dir=dir_listing_digest(B0_RAW), ft2_raw_dir=dir_listing_digest(FT2_RAW))


def protected_check(tag):
    base = read_json(RF/'protected_baseline.json')
    cur = protected_snapshot()
    diff = {k: (base[k] != cur[k]) for k in base if k != 'at'}
    changed = [k for k, v in diff.items() if v]
    detail = {}
    for k in ('files', 'user_modified'):
        if diff.get(k):
            detail[k] = sorted(f for f in set(base[k]) | set(cur[k]) if base[k].get(f) != cur[k].get(f))
    row = dict(at=now(), tag=tag, status='UNCHANGED' if not changed else 'CHANGED', changed=changed, detail=detail)
    p = RF/'protected_checks.json'
    rows = read_json(p) if p.exists() else []
    rows.append(row)
    write_json(p, rows)
    return row


# ------------------------------------------------------------------ lock
def assert_locked():
    lock = read_json(LOCK)
    assert lock['status'] == 'LOCKED', 'protocol not locked'
    assert sha(PROTOCOL) == lock['protocol_sha256'], 'protocol.json changed after lock'
    assert sha(AMENDMENT) == lock['amendment_sha256'], 'AMENDMENT.md changed after lock'
    for f, h in lock['code'].items():
        assert sha(ROOT/f) == h, f'locked code changed: {f}'
    for a in lock.get('post_lock_records', []):
        assert sha(ROOT/a['path']) == a['sha256'], f"post-lock record changed: {a['path']}"
    return lock


# ------------------------------------------------------------------ budget
def storage():
    size = sum(p.stat().st_size for r in [RF, CF, UF, CODE] if r.exists() for p in r.rglob('*') if p.is_file())
    free = shutil.disk_usage(ROOT).free/2**30
    return dict(new_GiB=size/2**30, free_GiB=free, ok=size/2**30 <= LIMITS['artifact_GiB'] and free >= LIMITS['reserve_GiB'])


def used(kind):
    p = RF/f'{kind}_sessions.json'
    if not p.exists():
        return 0.
    return sum(r['seconds'] if r.get('seconds') is not None else time.time()-r['start_unix'] for r in read_json(p))


@contextmanager
def session(kind, name, need_seconds=0.):
    """Ledger row opened before work starts (so a crash still counts the time) and closed with the measured seconds."""
    assert kind in ('gpu', 'cpu')
    st = storage()
    if not st['ok']:
        raise RuntimeError(f'INCOMPLETE_RESOURCE disk {st}')
    lim = LIMITS['GPU_seconds' if kind == 'gpu' else 'CPU_seconds']
    if used(kind)+need_seconds > lim:
        raise RuntimeError(f'INCOMPLETE_RESOURCE {kind}: used {used(kind):.0f}s + need {need_seconds:.0f}s > {lim:.0f}s')
    p = RF/f'{kind}_sessions.json'
    rows = read_json(p) if p.exists() else []
    row = dict(name=name, at=now(), start_unix=time.time(), seconds=None, status='RUNNING', pid=os.getpid())
    rows.append(row)
    write_json(p, rows)
    idx = len(rows)-1
    t = time.monotonic()
    status, err = 'COMPLETE', ''
    try:
        yield dict(deadline=time.monotonic()+lim-used(kind)+(time.monotonic()-t))
    except BaseException as e:
        status, err = 'INTERRUPTED', repr(e)[:400]
        raise
    finally:
        rows = read_json(p)
        rows[idx].update(seconds=time.monotonic()-t, end_at=now(), status=status, error=err)
        write_json(p, rows)


def close_stale_sessions():
    """A process killed mid-session leaves seconds=None; close it with wall time since start (counted, never dropped)."""
    import psutil
    for kind in ('gpu', 'cpu'):
        p = RF/f'{kind}_sessions.json'
        if not p.exists():
            continue
        rows = read_json(p)
        ch = False
        for r in rows:
            if r.get('seconds') is None and not psutil.pid_exists(r['pid']):
                r.update(seconds=time.time()-r['start_unix'], status='KILLED_COUNTED_WALL', end_at=now())
                ch = True
        if ch:
            write_json(p, rows)


ALLOWED_GPU_APPS = ('obs64.exe', 'obs-browser-page.exe', '[Insufficient Permissions]')


@contextmanager
def gpu_lock(name):
    """Shared transient lock used by every earlier round (runs/skin_multicondition_v1/gpu.lock); one GPU process at a time."""
    import subprocess
    import psutil
    q = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,process_name', '--format=csv,noheader'], capture_output=True, text=True)
    assert q.returncode == 0, q.stderr

    def user_app(line):
        if line.strip().endswith(ALLOWED_GPU_APPS):
            return True
        try:
            cmd = ' '.join(psutil.Process(int(line.split(',')[0])).cmdline())
        except Exception:
            return False
        return 'api\\server.py' in cmd or 'api/server.py' in cmd
    others = [l for l in q.stdout.strip().splitlines() if l.strip() and not user_app(l) and int(l.split(',')[0]) != os.getpid()]
    if others:
        raise RuntimeError('GPU has other compute processes: '+str(others))
    path = ROOT/'runs/skin_multicondition_v1/gpu.lock'
    if path.exists():
        old = read_json(path)
        try:
            live = abs(psutil.Process(old['pid']).create_time()-old['process_created']) < .1
        except psutil.NoSuchProcess:
            live = False
        raise RuntimeError(f'GPU lock present (live={live}): {old}')
    owner = dict(pid=os.getpid(), process_created=psutil.Process().create_time(), run_id=f'{VERSION}:{name}', at=now(), coexisting=q.stdout.strip())
    with path.open('x', encoding='utf-8') as f:
        json.dump(owner, f)
    try:
        yield owner
    finally:
        if path.exists() and read_json(path) == owner:
            path.unlink()
