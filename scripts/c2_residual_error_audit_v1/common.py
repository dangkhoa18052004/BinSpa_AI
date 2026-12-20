"""C2 residual error audit v1: paths, locked constants, IO helpers, protected-file checks.
Writes only under configs/reports/scripts c2_residual_error_audit_v1. Older-round modules are imported for pure functions only."""
import hashlib
import json
import shutil
import time
from pathlib import Path
from scripts.skin_multicondition_v1.common import ROOT, DATA, LABELS, now, sha, read_json, read_jsonl, write_json, write_csv

VERSION = 'c2_residual_error_audit_v1'
RF = ROOT/'reports'/VERSION
CF = ROOT/'configs'/VERSION
CODE = ROOT/'scripts'/VERSION
PROTOCOL = CF/'protocol.json'

C2R = ROOT/'reports/c2_ft2_b0_routing_v1'
SSR = ROOT/'reports/c2_seed_stability_v1'
FT2R = ROOT/'reports/ft2_shifted_context_v1'
PP = ROOT/'reports/post_pilot_inference_audit_v1'
PPU = ROOT/'runs/post_pilot_inference_audit_v1'
FOLDS = ROOT/'reports/skin_multicondition_v3_1/fold_manifest.json'
VAL = DATA/'coco/val.json'

SEEDS = [2026, 43, 44]
CKPT = {
    'B0': (ROOT/'models/candidates/skin_multicondition_v1_rr1/detector.pt', 'fcf6a55130ff32db9ec92594f87f5eba4e6ced9725d7619e9b749add7c00709d'),
    'FT2_2026': (ROOT/'runs/ft2_shifted_context_v1/train/final_EMA.pt', 'df948cb79da68143f69f891e8495d3e997cdb19a6704dc79a502025efc36af76'),
    'FT2_43': (ROOT/'runs/c2_seed_stability_v1/seed43/train/final_EMA.pt', 'a65d1dd65e41e93f71a10e749c20edad5ca7df97a4e5a49dce3f953fffee8ad3'),
    'FT2_44': (ROOT/'runs/c2_seed_stability_v1/seed44/train/final_EMA.pt', '1e2b53c2684530d119405f00d25f8a4d10e41ec71f7b125b7f01991e4b419f31'),
}
RAW = {
    'B0': PPU/'P1/B0',
    2026: ROOT/'runs/c2_ft2_b0_routing_v1/raw/FT2',
    43: ROOT/'runs/c2_seed_stability_v1/seed43/raw/FT2',
    44: ROOT/'runs/c2_seed_stability_v1/seed44/raw/FT2',
}
PRED = {
    'B0': ROOT/'reports/full_train_lr_pilot_v1/validation/B0/predictions.jsonl',
    2026: C2R/'predictions/predictions.jsonl',
    43: SSR/'seed43/predictions_C2/predictions.jsonl',
    44: SSR/'seed44/predictions_C2/predictions.jsonl',
}
PRED_SHA = {
    'B0': '843f5371e61edf9b5d6838a1c758b458b91a4119df3c0a1f7c5790fd2730eeac',
    2026: '5254b342d063e8d883cfa6474ec3212a4f5062d21156880d530388ff6efcb3ff',
    43: 'c1f9c5720170566248a7f250f702f0af9d1821857d81a4cd176a5a8b9a4c7759',
    44: '7c5ddabb975109e0101cc68148405897d113c3830c74a2391985437bbaf27e45',
}
THR = {
    'B0': (PP/'threshold_search', 'B0_P0'),
    2026: (C2R/'threshold_search', 'C2'),
    43: (SSR/'seed43/threshold_search', 'C2'),
    44: (SSR/'seed44/threshold_search', 'C2'),
}
B0_CLASSES = [4, 7]
ROUTE = {k: ('B0' if k in B0_CLASSES else 'FT2') for k in range(8)}
PROTECTED_CLASSES = [4, 6, 7]
FLOOR = .001
HEAD_CAP = 2000
LIMITS = dict(CPU_seconds=1.5*3600, artifact_GiB=1.0, reserve_GiB=15)
PROTECTED_ROOTS = ['reports/c2_seed_stability_v1', 'configs/c2_seed_stability_v1', 'reports/c2_ft2_b0_routing_v1', 'configs/c2_ft2_b0_routing_v1',
                   'reports/ft2_shifted_context_v1', 'configs/ft2_shifted_context_v1', 'runs/c2_ft2_b0_routing_v1/raw/FT2',
                   'runs/c2_seed_stability_v1/seed43/raw/FT2', 'runs/c2_seed_stability_v1/seed44/raw/FT2', 'runs/post_pilot_inference_audit_v1/P1/B0',
                   'reports/post_pilot_inference_audit_v1/threshold_search/B0_P0_full'] + \
                  [f'reports/post_pilot_inference_audit_v1/threshold_search/B0_P0_logo_{i}' for i in range(8)]
PROTECTED_FILES = ['reports/full_train_lr_pilot_v1/validation/B0/predictions.jsonl', 'datasets/skin_multicondition_v1/coco/val.json',
                   'reports/skin_multicondition_v3_1/fold_manifest.json', 'scripts/skin_multicondition_v4/cache.py',
                   'scripts/skin_multicondition_v1/evaluation/evaluator.py', 'scripts/skin_multicondition_v1/error_analysis.py',
                   'scripts/post_pilot_inference_audit_v1/engine.py', 'scripts/c2_ft2_b0_routing_v1/route.py', 'scripts/skin_multicondition_v4/gates.py']
USER_MODIFIED = ['README.md', 'api/demo.html', 'scripts/evaluation_v2/display_policy.py', 'scripts/phase2/tiered_pipeline.py', 'tests/test_api_tiered.py']


def h(text):
    return hashlib.sha256(('c2rea|'+str(text)).encode()).hexdigest()


def protected_list():
    files = [ROOT/p for p in PROTECTED_FILES]
    for r in PROTECTED_ROOTS:
        files += sorted(p for p in (ROOT/r).rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    return files


def protected_check():
    d = read_json(RF/'protected_files.json')
    bad = [p for p, v in d['hashes'].items() if not (ROOT/p).exists() or sha(ROOT/p) != v]
    bad += [p for p, v in d['checkpoints'].items() if not (ROOT/p).exists() or sha(ROOT/p) != v]
    assert not bad, 'PROTECTED FILE CHANGED: '+str(bad[:10])
    return dict(hashed=len(d['hashes']), checkpoints=len(d['checkpoints']), status='UNCHANGED')


def assert_protocol_locked():
    lock = read_json(RF/'protocol_lock.json')
    assert lock['status'] == 'LOCKED' and sha(PROTOCOL) == lock['protocol_sha256'], 'protocol changed after lock'
    return lock


def storage():
    size = sum(p.stat().st_size for root in [RF, CF, CODE] if root.exists() for p in root.rglob('*') if p.is_file())
    free = shutil.disk_usage(ROOT).free/2**30
    assert size/2**30 <= LIMITS['artifact_GiB'] and free >= LIMITS['reserve_GiB'], f'INCOMPLETE_RESOURCE new={size/2**30:.3f} free={free:.1f}'
    return dict(new_GiB=size/2**30, free_GiB=free)


def cpu_session(name):
    """Append a CPU session record (wall seconds) to cpu_sessions.json."""
    class S:
        def __enter__(self):
            storage()
            self.t = time.monotonic()
            self.at = now()
            return self

        def __exit__(self, et, ev, tb):
            p = RF/'cpu_sessions.json'
            rows = read_json(p) if p.exists() else []
            rows.append(dict(name=name, at=self.at, end_at=now(), seconds=time.monotonic()-self.t, status='COMPLETE' if et is None else 'INTERRUPTED', error=repr(ev)[:300] if ev else ''))
            write_json(p, rows)
            return False
    return S()


def thresholds(system):
    """{'full': [8], 'held': {image_id: [8]}, 'fold_of': {image_id: fold}} for one system, plus fit/held disjointness check."""
    d, pre = THR[system]
    folds = read_json(FOLDS)['folds']
    full = read_json(d/f'{pre}_full/result.json')['thresholds']
    held, fold_of = {}, {}
    for f in folds:
        r = read_json(d/f"{pre}_{f['name']}/result.json")
        assert not set(r['fit_ids']) & set(f['held_ids'])
        for iid in f['held_ids']:
            held[iid] = r['thresholds']
            fold_of[iid] = f['name']
    return dict(full=full, held=held, fold_of=fold_of)
