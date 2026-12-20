"""C2 label-lineage audit v1: paths, locked constants, protected-file checks, CPU ledger.
Writes only under reports/c2_label_lineage_audit_v1. Older-round modules are imported for pure functions only."""
import hashlib
import json
import shutil
import time
from pathlib import Path

import numpy as np

from scripts.skin_multicondition_v1.common import ROOT, DATA, LABELS, now, sha, read_json, read_jsonl, write_json, write_csv

VERSION = 'c2_label_lineage_audit_v1'
RF = ROOT/'reports'/VERSION
CF = ROOT/'configs'/VERSION
CODE = ROOT/'scripts'/VERSION
PANEL = RF/'panel'
PROTOCOL = CF/'protocol.json'

AUTHOR = ROOT/'data_raw/acnedet_author'
RR = DATA/'recall_recovery_v1'
POOL = ROOT/'configs/c2_seed_stability_v1/pool_manifest.jsonl'
POOL_SHA = '36dd87d34712336e759a9f749d074502e9fc3151a5bc98115cbd4f9e451903d9'
PRIOR = ROOT/'reports/c2_residual_error_audit_v1'
NON_TARGET = ['nevus', 'other']
TOL = dict(f64=1e-6, yoloA=1e-6, yoloB=1e-5, f32=2e-3, lb64=1e-6, lb32=2e-3, author_box=1e-6)
TILE = 1920
S = 1280
LIMITS = dict(CPU_seconds=3600, artifact_GiB=0.5, reserve_GiB=15)
CKPT = {
    'B0': (ROOT/'models/candidates/skin_multicondition_v1_rr1/detector.pt', 'fcf6a55130ff32db9ec92594f87f5eba4e6ced9725d7619e9b749add7c00709d'),
    'FT2_2026': (ROOT/'runs/ft2_shifted_context_v1/train/final_EMA.pt', 'df948cb79da68143f69f891e8495d3e997cdb19a6704dc79a502025efc36af76'),
    'FT2_43': (ROOT/'runs/c2_seed_stability_v1/seed43/train/final_EMA.pt', 'a65d1dd65e41e93f71a10e749c20edad5ca7df97a4e5a49dce3f953fffee8ad3'),
    'FT2_44': (ROOT/'runs/c2_seed_stability_v1/seed44/train/final_EMA.pt', '1e2b53c2684530d119405f00d25f8a4d10e41ec71f7b125b7f01991e4b419f31'),
}
PROTECTED_ROOTS = ['data_raw/acnedet_author', 'datasets/skin_multicondition_v1/coco', 'datasets/skin_multicondition_v1/yolo/labels',
                   'datasets/skin_multicondition_v1/recall_recovery_v1/labels', 'reports/c2_residual_error_audit_v1', 'configs/c2_residual_error_audit_v1',
                   'reports/c2_seed_stability_v1', 'configs/c2_seed_stability_v1', 'reports/c2_ft2_b0_routing_v1', 'configs/c2_ft2_b0_routing_v1',
                   'configs/ft2_shifted_context_v1', 'models/candidates/skin_multicondition_v1_rr1', 'api']
PROTECTED_FILES = ['datasets/skin_multicondition_v1/manifest.jsonl', 'datasets/skin_multicondition_v1/build.json', 'datasets/skin_multicondition_v1/data.yaml',
                   'datasets/skin_multicondition_v1/recall_recovery_v1/manifest.jsonl', 'datasets/skin_multicondition_v1/recall_recovery_v1/excluded.jsonl',
                   'datasets/skin_multicondition_v1/recall_recovery_v1/data.yaml', 'datasets/acnedet_master_split.csv', 'data_raw/labelme.zip',
                   'data_raw/acnedet_roboflow/acnedet.v1i.coco/train/_annotations.coco.json', 'reports/skin_multicondition_v1/data_audit.json',
                   'scripts/skin_multicondition_v1/data/build.py', 'scripts/skin_multicondition_v1/finetune_data.py', 'scripts/skin_multicondition_v1/recall_recovery.py',
                   'scripts/skin_multicondition_v1/evaluation/evaluator.py', 'scripts/skin_multicondition_v1/error_analysis.py',
                   'scripts/nb1_parent_context_v1/data.py', 'scripts/nb1_parent_context_v1/pool.py', 'scripts/c2_ft2_b0_routing_v1/route.py']
USER_MODIFIED = ['README.md', 'api/demo.html', 'scripts/evaluation_v2/display_policy.py', 'scripts/phase2/tiered_pipeline.py', 'tests/test_api_tiered.py']


def h(text):
    return hashlib.sha256(('c2lla|'+str(text)).encode()).hexdigest()


def protected_list():
    files = [ROOT/p for p in PROTECTED_FILES]
    for r in PROTECTED_ROOTS:
        files += sorted(p for p in (ROOT/r).rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    return files


def protected_check():
    d = read_json(RF/'protected_files.json')
    bad = [p for p, v in d['hashes'].items() if not (ROOT/p).exists() or sha(ROOT/p) != v]
    bad += [p for p, v in d['checkpoints'].items() if not (ROOT/p).exists() or sha(ROOT/p) != v]
    bad += [p for p, v in d['user_modified_worktree_files'].items() if not (ROOT/p).exists() or sha(ROOT/p) != v]
    assert not bad, 'PROTECTED FILE CHANGED: '+str(bad[:10])
    return dict(hashed=len(d['hashes']), checkpoints=len(d['checkpoints']), user_files=len(d['user_modified_worktree_files']), status='UNCHANGED')


def assert_protocol_locked():
    lock = read_json(RF/'protocol_lock.json')
    assert lock['status'] == 'LOCKED' and sha(PROTOCOL) == lock['protocol_sha256'], 'protocol changed after lock'
    for a in lock.get('addenda', []):
        assert sha(ROOT/a['path']) == a['sha256'], 'addendum changed after lock'
    return lock


def storage():
    size = sum(p.stat().st_size for root in [RF, CF, CODE] if root.exists() for p in root.rglob('*') if p.is_file())
    free = shutil.disk_usage(ROOT).free/2**30
    assert size/2**30 <= LIMITS['artifact_GiB'] and free >= LIMITS['reserve_GiB'], f'INCOMPLETE_RESOURCE new={size/2**30:.3f} free={free:.1f}'
    return dict(new_GiB=size/2**30, free_GiB=free)


def cpu_session(name):
    class S_:
        def __enter__(self):
            storage()
            self.t = time.monotonic()
            self.at = now()
            return self

        def __exit__(self, et, ev, tb):
            p = RF/'cpu_sessions.json'
            rows = read_json(p) if p.exists() else []
            rows.append(dict(name=name, at=self.at, end_at=now(), seconds=time.monotonic()-self.t,
                             status='COMPLETE' if et is None else 'INTERRUPTED', error=repr(ev)[:300] if ev else ''))
            total = sum(r['seconds'] for r in rows)
            write_json(p, rows)
            assert total <= LIMITS['CPU_seconds'], 'CPU budget exceeded'
            return False
    return S_()


def iou_xyxy(a, b):
    a = np.asarray(a, float).reshape(-1, 4)
    b = np.asarray(b, float).reshape(-1, 4)
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = np.clip(rb-lt, 0, None)
    inter = wh[..., 0]*wh[..., 1]
    aa = (a[:, 2]-a[:, 0])*(a[:, 3]-a[:, 1])
    bb = (b[:, 2]-b[:, 0])*(b[:, 3]-b[:, 1])
    return inter/np.maximum(aa[:, None]+bb[None, :]-inter, 1e-12), inter/np.maximum(aa[:, None], 1e-12)
