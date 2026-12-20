"""c2_post_lineage_development_v1: paths, locked inputs, IO helpers, CPU/storage guard.
Writes only under configs/reports/scripts c2_post_lineage_development_v1. Older modules are imported for pure functions only."""
import hashlib
import json
import shutil
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
VERSION = 'c2_post_lineage_development_v1'
RF = ROOT/'reports'/VERSION
CF = ROOT/'configs'/VERSION
CODE = ROOT/'scripts'/VERSION
PROTOCOL = CF/'protocol.json'

LABELS = ['closed_comedo', 'open_comedo', 'papule', 'pustule', 'nodule', 'melasma', 'atrophic_scar', 'hypertrophic_scar']
VAL = ROOT/'datasets/skin_multicondition_v1/coco/val.json'
TRAIN = ROOT/'datasets/skin_multicondition_v1/coco/train.json'
MANIFEST = ROOT/'datasets/skin_multicondition_v1/manifest.jsonl'
DATA_AUDIT = ROOT/'reports/skin_multicondition_v1/data_audit.json'
FOLDS = ROOT/'reports/skin_multicondition_v3_1/fold_manifest.json'
SEED_CMP = ROOT/'reports/c2_seed_stability_v1/comparison_all_seeds.csv'
SEED_CLS = ROOT/'reports/c2_seed_stability_v1/per_class_all_seeds.csv'

MODELS = ['B0', 'C2_2026', 'C2_43', 'C2_44']
PRED = {
    'B0': ROOT/'reports/full_train_lr_pilot_v1/validation/B0/predictions.jsonl',
    'C2_2026': ROOT/'reports/c2_ft2_b0_routing_v1/predictions/predictions.jsonl',
    'C2_43': ROOT/'reports/c2_seed_stability_v1/seed43/predictions_C2/predictions.jsonl',
    'C2_44': ROOT/'reports/c2_seed_stability_v1/seed44/predictions_C2/predictions.jsonl',
}
THR = {
    'B0': (ROOT/'reports/post_pilot_inference_audit_v1/threshold_search', 'B0_P0'),
    'C2_2026': (ROOT/'reports/c2_ft2_b0_routing_v1/threshold_search', 'C2'),
    'C2_43': (ROOT/'reports/c2_seed_stability_v1/seed43/threshold_search', 'C2'),
    'C2_44': (ROOT/'reports/c2_seed_stability_v1/seed44/threshold_search', 'C2'),
}
SUBSETS = {'S0': [], 'S1': [155], 'S2': [86], 'S3': [155, 86]}
SUSPECT = {155: 256, 86: 68}

RR_POOL = ROOT/'datasets/skin_multicondition_v1/recall_recovery_v1/manifest.jsonl'
FT2_POOL = ROOT/'configs/ft2_shifted_context_v1/pool_manifest.jsonl'
NB1_POOL = ROOT/'configs/nb1_parent_context_v1/pool_manifest.jsonl'
RR_RUNS = {s: ROOT/f'runs/skin_multicondition_v1/skin_multicondition_v1_rr_ft_B_s{s}_full_20261112_01' for s in (42, 43, 44)}
V4_RUNS = {a: ROOT/f'runs/skin_multicondition_v4/{a}_s42_full' for a in ('R0', 'R1')}
CHECKPOINTS = ['models/candidates/skin_multicondition_v1_rr1/detector.pt',
               'runs/skin_multicondition_v1/skin_multicondition_v1_yolo26s_A_s44_full_20261111_01/weights/best.pt']
USER_MODIFIED = ['README.md', 'api/demo.html', 'scripts/evaluation_v2/display_policy.py', 'scripts/phase2/tiered_pipeline.py', 'tests/test_api_tiered.py']
EVAL_CODE = ['scripts/skin_multicondition_v1/evaluation/evaluator.py', 'scripts/skin_multicondition_v1/error_analysis.py',
             'scripts/skin_multicondition_v1/train_recovery.py', 'configs/skin_multicondition_v1/recall_recovery_finetune_v1.json',
             'configs/skin_multicondition_v1/benchmark.yaml']
LIMITS = dict(CPU_seconds=0.5*3600, artifact_GiB=0.1, reserve_GiB=15)


def now():
    return time.strftime('%Y-%m-%dT%H:%M:%S%z')


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def read_json(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))


def read_jsonl(p):
    return [json.loads(l) for l in Path(p).read_text(encoding='utf-8').splitlines() if l.strip()]


def write_json(p, d):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    Path(p).write_text(json.dumps(d, indent=2, ensure_ascii=False, default=float), encoding='utf-8')


def write_csv(p, rows):
    import csv
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(p, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def rel(p):
    # absolute() not resolve(): the RR pool folder is a junction to C: (storage_migration.json); keep the E: path
    return str(Path(p).absolute().relative_to(ROOT)).replace('\\', '/')


def input_files():
    files = [VAL, TRAIN, MANIFEST, DATA_AUDIT, FOLDS, SEED_CMP, SEED_CLS, RR_POOL, FT2_POOL, NB1_POOL] + list(PRED.values())
    for d, pre in THR.values():
        files += [d/f'{pre}_full/result.json'] + [d/f'{pre}_logo_{i}/result.json' for i in range(8)]
    for run in RR_RUNS.values():
        files += sorted(run.glob('val_epoch_*.json')) + [run/'results.csv', run/'run_manifest.json', run/'args.yaml']
    for run in V4_RUNS.values():
        files += sorted(run.glob('val_epoch_*/predictions.jsonl'))
    files += [ROOT/p for p in EVAL_CODE]
    return files


def protected_snapshot():
    return dict(inputs={rel(p): sha(p) for p in input_files()},
                checkpoints={p: sha(ROOT/p) for p in CHECKPOINTS},
                user_modified={p: sha(ROOT/p) for p in USER_MODIFIED})


def assert_locked():
    lock = read_json(RF/'protocol_lock.json')
    assert lock['status'] == 'LOCKED' and sha(PROTOCOL) == lock['protocol_sha256'], 'protocol changed after lock'
    for a in lock.get('amendments', []):
        assert sha(ROOT/a['path']) == a['sha256'], f"amendment changed: {a['path']}"
    return lock


def storage():
    size = sum(p.stat().st_size for r in [RF, CF, CODE] if r.exists() for p in r.rglob('*') if p.is_file())
    free = shutil.disk_usage(ROOT).free/2**30
    assert size/2**30 <= LIMITS['artifact_GiB'] and free >= LIMITS['reserve_GiB'], f'INCOMPLETE_RESOURCE new={size/2**30:.3f} free={free:.1f}'
    return dict(new_GiB=size/2**30, free_GiB=free)


class cpu_session:
    def __init__(self, name):
        self.name = name

    def __enter__(self):
        storage()
        p = RF/'cpu_sessions.json'
        used = sum(r['seconds'] for r in read_json(p)) if p.exists() else 0.
        assert used < LIMITS['CPU_seconds'], 'CPU budget exhausted'
        self.t, self.at = time.monotonic(), now()
        return self

    def __exit__(self, et, ev, tb):
        p = RF/'cpu_sessions.json'
        rows = read_json(p) if p.exists() else []
        rows.append(dict(name=self.name, at=self.at, end_at=now(), seconds=time.monotonic()-self.t,
                         status='COMPLETE' if et is None else 'INTERRUPTED', error=repr(ev)[:300] if ev else ''))
        write_json(p, rows)
        return False
