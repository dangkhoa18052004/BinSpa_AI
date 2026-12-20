"""C2 seed stability (FT2 recipe re-trained with seeds 43/44; C2_s = FT2_s + fixed B0 for nodule/hypertrophic): paths, constants, ledger, task board.
Writes only under configs/reports/runs/scripts c2_seed_stability_v1 (plus the shared transient GPU lock).
Older-round modules are imported for pure functions only; every function that writes is redefined here."""
import csv
import hashlib
import json
import os
import shutil
import time
from contextlib import contextmanager, nullcontext
from scripts.skin_multicondition_v1.common import (ROOT, DATA, LABELS, Path, now, sha, read_json, read_jsonl,
                                                   write_json, write_csv, jsonl, command)

VERSION = 'c2_seed_stability_v1'
RF = ROOT/'reports'/VERSION
CF = ROOT/'configs'/VERSION
UF = ROOT/'runs'/VERSION
CODE = ROOT/'scripts'/VERSION

B0 = ROOT/'models/candidates/skin_multicondition_v1_rr1/detector.pt'
B0_SHA = 'fcf6a55130ff32db9ec92594f87f5eba4e6ced9725d7619e9b749add7c00709d'
NB1 = ROOT/'runs/nb1_parent_context_v1/train/final_EMA.pt'
NB1_SHA = 'f0d6b9f82b30f7501874ad0af0f99a68016daba9a0279f62d2df8199f55b50b3'
FT1 = ROOT/'runs/b0_ft_nb1_v1/train/final_EMA.pt'
FT1_SHA = '775114aa746896c53c6896000d0038be140817535f0dc9372068ccea8f4a3a8d'
FT2 = ROOT/'runs/ft2_shifted_context_v1/train/final_EMA.pt'
FT2_SHA = 'df948cb79da68143f69f891e8495d3e997cdb19a6704dc79a502025efc36af76'
FT2R = ROOT/'reports/ft2_shifted_context_v1'
FT2C = ROOT/'configs/ft2_shifted_context_v1'
FT2U = ROOT/'runs/ft2_shifted_context_v1'
FT2S = ROOT/'scripts/ft2_shifted_context_v1'
FT2_REC = FT2R/'validation/FT2/predictions.jsonl'
FT2_PRED_SHA = 'db0fbacf6d27fad08240c70f59e8209abc0b381514a2265cc6f637f541dc420d'
C2R = ROOT/'reports/c2_ft2_b0_routing_v1'
C2C = ROOT/'configs/c2_ft2_b0_routing_v1'
C2U = ROOT/'runs/c2_ft2_b0_routing_v1'
C2S = ROOT/'scripts/c2_ft2_b0_routing_v1'
C2_REC = C2R/'predictions/predictions.jsonl'
C2_PRED_SHA = '5254b342d063e8d883cfa6474ec3212a4f5062d21156880d530388ff6efcb3ff'
C2_PROTOCOL_SHA = '52b50fa90862e7e15352012cc84a58fa84455537438acce75f8937cfeb1b85ec'
FT2_PROTOCOL_SHA = 'd8cd2edcbabca5fae6d02aa2d9646ee213f68971663225fee47d2ac3b964fab9'
POOL_SHA = '36dd87d34712336e759a9f749d074502e9fc3151a5bc98115cbd4f9e451903d9'
ORDER2026_SHA = '92d7b0a488b6206294c3767b538d0d9acc32749317e2000ba0ae95b7d958cc39'
SEEDS_NEW = [43, 44]
SEEDS_ALL = [2026, 43, 44]
EPOCHS = 60
UPDATES = 5700
PER_EPOCH = 95
MICRO = 2
ACCUM = 4
CACHE_GiB = 8.
B0_CLASSES = [4, 7]
ROUTE2 = {k: ('B0' if k in B0_CLASSES else 'FT2') for k in range(8)}
UNION_ORDER = ['FT2', 'B0']
PRETRAINED = ROOT/'models/phase1/pretrained/yolo26s.pt'
PRETRAINED_SHA = '646f8bc3fe0a656803d95c294f7852321748cb29d13466a1af8862e2db384a1b'

NB1R = ROOT/'reports/nb1_parent_context_v1'
NB1C = ROOT/'configs/nb1_parent_context_v1'
NB1U = ROOT/'runs/nb1_parent_context_v1'
NB1S = ROOT/'scripts/nb1_parent_context_v1'
FT1R = ROOT/'reports/b0_ft_nb1_v1'
FT1C = ROOT/'configs/b0_ft_nb1_v1'
FT1U = ROOT/'runs/b0_ft_nb1_v1'
FT1S = ROOT/'scripts/b0_ft_nb1_v1'
DR = ROOT/'reports/ft2_coverage_design_v1'
DC = ROOT/'configs/ft2_coverage_design_v1'
DS = ROOT/'scripts/ft2_coverage_design_v1'
C1R = ROOT/'reports/b0_nb1_class_routing_v1'
C1C = ROOT/'configs/b0_nb1_class_routing_v1/protocol.json'
C1V = ROOT/'reports/c1_verification_v1'
PP = ROOT/'reports/post_pilot_inference_audit_v1'
PPU = ROOT/'runs/post_pilot_inference_audit_v1'
PILOT_R = ROOT/'reports/full_train_lr_pilot_v1'
FOLDS = ROOT/'reports/skin_multicondition_v3_1/fold_manifest.json'
GATES = ROOT/'scripts/skin_multicondition_v4/gates.py'
GATES_SHA = 'ded5c4642981d0903ac444663d9cbdf2c1d0c2eb97d61fbc74ad801aada0f002'

B0_REC = PILOT_R/'validation/B0/predictions.jsonl'
NB1_REC = NB1R/'validation/NB1/predictions.jsonl'
C1_REC = C1R/'predictions/predictions.jsonl'
FT1_REC = FT1R/'validation/FT1/predictions.jsonl'

FT1_PROTOCOL_SHA = '74d147e9f134c8a710cdc46ba367235f014712b8ec38b41df91e234432e0d8bd'
FT1_PRED_SHA = '11cde0e0ae4435ed0be4d3a4385f42b598cde8daf78130fdd2a70429450479e5'

EXPECTED = {
    'models/candidates/skin_multicondition_v1_rr1/detector.pt': B0_SHA,
    'runs/ft2_shifted_context_v1/train/final_EMA.pt': FT2_SHA,
    'runs/nb1_parent_context_v1/train/final_EMA.pt': NB1_SHA,
    'reports/ft2_shifted_context_v1/validation/FT2/predictions.jsonl': FT2_PRED_SHA,
    'datasets/skin_multicondition_v1/coco/val.json': 'af182889a31125dceeebb1bc0554c0e97ea22ddbf75a69ec9ae2f4be508d0cf9',
    'reports/skin_multicondition_v3_1/fold_manifest.json': '2accc5af4fa2aa2d4615611f3e47af83c56305a37f31ba56f294959d652bb7a9',
    'scripts/skin_multicondition_v4/gates.py': GATES_SHA,
}
THRESHOLDS = [.13427734375, .1370849609375, .20556640625, .25390625, .22265625, .259765625, .1949462890625, .052032470703125]
NB1_CLASSES = [1, 2]
ROUTE = {k: ('NB1' if k in NB1_CLASSES else 'B0') for k in range(8)}
PROTECTED = [4, 6, 7]
SEED = 2026  # evaluation search/bootstrap seed (fixed, as in the FT2/C2 evaluation protocol); training seeds are SEEDS_NEW
LIMITS = dict(GPU_seconds=4*3600, CPU_seconds=4*3600, artifact_GiB=6, reserve_GiB=15)
TASKS = [f'S-{i:02}' for i in range(14)]
TITLES = ['preflight + source reading', 'nodule policy audit (pre-training, existing caches)', 'seeded schedule generator (2026 proof) + schedules 43/44', 'protocol lock (both seeds, recipe, evaluation, conclusion rules)',
          'QA seed43 (init, schedule/aug, data, step0, accumulation, resume, export)', 'QA seed44', 'dry-runs <=50 updates/seed + resource estimate + training/evaluation locks',
          'main train seed43', 'main train seed44', 'export verification + P0 raw inference + C2_s build + online parity', 'threshold search + gates per seed', 'stability statistics + bootstrap + transitions', 'conclusion', 'handoff']
DEPS = ['', '00', '00', '01,02', '03', '03', '04,05', '06', '07', '08', '09', '10', '11', '12']


def RS(seed):
    return RF/f'seed{seed}'


def CS(seed):
    return CF/f'seed{seed}'


def US(seed):
    return UF/f'seed{seed}'


USER_MODIFIED = ['README.md', 'api/demo.html', 'scripts/evaluation_v2/display_policy.py', 'scripts/phase2/tiered_pipeline.py', 'tests/test_api_tiered.py']


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def storage():
    size = sum(p.stat().st_size for root in [RF, CF, UF, CODE] if root.exists() for p in root.rglob('*') if p.is_file())
    free = shutil.disk_usage(ROOT).free/2**30
    assert size/2**30 <= LIMITS['artifact_GiB'] and free >= LIMITS['reserve_GiB'], f'INCOMPLETE_RESOURCE disk new={size/2**30:.3f} free={free:.1f}'
    return dict(new_GiB=size/2**30, free_GiB=free)


def used(kind):
    p = RF/f'{kind}_sessions.json'
    return sum(r['seconds'] if 'seconds' in r else time.time()-r['start_unix'] for r in (read_json(p) if p.exists() else []))


ALLOWED_GPU_APPS = ('obs64.exe', 'obs-browser-page.exe', '[Insufficient Permissions]')


@contextmanager
def gpu_lock(run_id):
    import psutil
    from scripts.skin_multicondition_v1.common import RUNS
    q = command(['nvidia-smi', '--query-compute-apps=pid,process_name', '--format=csv,noheader'])
    assert q['exit_code'] == 0

    def user_app(line):
        """User display apps, or the user's own local API server (api/server.py) — tolerated, recorded, never terminated."""
        if line.strip().endswith(ALLOWED_GPU_APPS):
            return True
        try:
            cmd = ' '.join(psutil.Process(int(line.split(',')[0])).cmdline())
        except Exception:
            return False
        return 'api\\server.py' in cmd or 'api/server.py' in cmd
    others = [l for l in q['stdout'].strip().splitlines() if l.strip() and not user_app(l)]
    if others:
        raise RuntimeError('GPU has other compute processes: '+str(others))
    path = RUNS/'gpu.lock'
    if path.exists():
        old = read_json(path)
        try:
            live = abs(psutil.Process(old['pid']).create_time()-old['process_created']) < .1
        except psutil.NoSuchProcess:
            live = False
        raise RuntimeError(f"GPU lock present (live={live}): {old}")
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
        p = RF/f'{kind}_sessions.json'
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
            r['error'] = repr(e)[:500]
            raise
        finally:
            r.update(seconds=time.monotonic()-t, end_at=now())
            write_json(p, rows)


def task(tid, status, evidence, reason=''):
    p = RF/'task_board.csv'
    if p.exists():
        rows = list(csv.DictReader(p.open(encoding='utf8')))
    else:
        rows = [dict(task=t, title=TITLES[i], depends_on=DEPS[i], status='TODO', started='', finished='', evidence='', reason='') for i, t in enumerate(TASKS)]
    r = rows[TASKS.index(tid)]
    if status == 'IN_PROGRESS' and not r['started']:
        r['started'] = now()
    if status in ('DONE', 'NOT_APPLICABLE', 'BLOCKED', 'INCOMPLETE_TECHNICAL', 'INCOMPLETE_RESOURCE'):
        r['finished'] = now()
        r['started'] = r['started'] or r['finished']
    r.update(status=status, evidence=evidence, reason=reason)
    write_csv(p, rows, list(rows[0]))


def history(task_id, event, action=''):
    p = RF/'technical_history.json'
    rows = read_json(p) if p.exists() else []
    rows.append(dict(at=now(), task=task_id, event=event, action=action))
    write_json(p, rows)


def protected_check():
    d = read_json(RF/'protected_files.json')
    bad = [p for p, h in d['hashes'].items() if not Path(p).exists() or sha(p) != h]
    bad += [p for p, st in d.get('size_mtime', {}).items() if not Path(p).exists() or [Path(p).stat().st_size, Path(p).stat().st_mtime_ns] != st]
    assert not bad, 'PROTECTED FILE CHANGED: '+str(bad[:10])
    return dict(hashed=len(d['hashes']), size_mtime=len(d.get('size_mtime', {})))


def code_hashes():
    return {p.relative_to(ROOT).as_posix(): sha(p) for p in sorted(CODE.rglob('*.py')) if '__pycache__' not in p.parts}


def assert_locked(name='training_lock.json'):
    lock = read_json(RF/name)
    assert lock['status'] == 'LOCKED'
    bad = [p for p, h in lock['hashes'].items() if sha(ROOT/p) != h]
    assert not bad, f'locked file changed: {bad}'
    return lock


def quiet_ultralytics():
    import logging
    from ultralytics.utils import LOGGER

    class F(logging.Filter):
        def filter(self, record):
            return "'half' is deprecated" not in record.getMessage()
    LOGGER.addFilter(F())
