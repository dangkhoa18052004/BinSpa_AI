"""FT2 coverage design round (no training): paths, ledger, task board. Writes only under reports/configs/scripts ft2_coverage_design_v1."""
import csv
import os
import shutil
import time
from contextlib import contextmanager
from scripts.skin_multicondition_v1.common import (ROOT, DATA, LABELS, Path, now, sha, read_json, read_jsonl, write_json, write_csv, jsonl, command)

VERSION = 'ft2_coverage_design_v1'
RD = ROOT/'reports'/VERSION
CD = ROOT/'configs'/VERSION
CODE = ROOT/'scripts'/VERSION
NB1C = ROOT/'configs/nb1_parent_context_v1'
NB1R = ROOT/'reports/nb1_parent_context_v1'
FT1R = ROOT/'reports/b0_ft_nb1_v1'
OLD_POOL = NB1C/'pool_manifest.jsonl'
OLD_ORDER = NB1C/'sample_order.jsonl'
OLD_POOL_SHA = 'dfa5a59ed0cc328e1c0e567895f6c1a09dfcfd1326724d19530163864982e2ca'
OLD_ORDER_SHA = 'f5ddfca05f135bc7824cf3bc10375288b303384894faed1525705d02f6e259ad'
TILE = 1920
S = 1280
PROTECTED = [4, 6, 7]
FOCUS = ['nodule', 'melasma', 'atrophic_scar', 'hypertrophic_scar']
LIMITS = dict(CPU_seconds=2*3600, artifact_GiB=2, reserve_GiB=15)
TASKS = ['D-00', 'D-01', 'D-02', 'D-03', 'D-04', 'D-05', 'D-06', 'D-07']
TITLES = ['preflight + evidence', 'reproduce current coverage', 'design rules (before pool)', 'candidate pool', 'simulated schedule', 'old vs new comparison', 'geometry/label QA + panel', 'reports']


def storage():
    size = sum(p.stat().st_size for root in [RD, CD, CODE] if root.exists() for p in root.rglob('*') if p.is_file())
    free = shutil.disk_usage(ROOT).free/2**30
    assert size/2**30 <= LIMITS['artifact_GiB'] and free >= LIMITS['reserve_GiB'], 'INCOMPLETE_RESOURCE disk'
    return dict(new_GiB=size/2**30, free_GiB=free)


def used():
    p = RD/'cpu_sessions.json'
    return sum(r.get('seconds', 0) for r in (read_json(p) if p.exists() else []))


@contextmanager
def session(name):
    storage()
    assert LIMITS['CPU_seconds']-used() > 60, 'INCOMPLETE_RESOURCE CPU'
    p = RD/'cpu_sessions.json'
    rows = read_json(p) if p.exists() else []
    r = dict(name=name, pid=os.getpid(), at=now(), status='RUNNING')
    rows.append(r)
    write_json(p, rows)
    t = time.monotonic()
    try:
        yield
        r['status'] = 'COMPLETE'
    except BaseException as e:
        r.update(status='INTERRUPTED', error=repr(e)[:400])
        raise
    finally:
        r.update(seconds=time.monotonic()-t, end_at=now())
        write_json(p, rows)


def task(tid, status, evidence):
    p = RD/'task_board.csv'
    rows = list(csv.DictReader(p.open(encoding='utf8'))) if p.exists() else [dict(task=t, title=TITLES[i], status='TODO', at='', evidence='') for i, t in enumerate(TASKS)]
    rows[TASKS.index(tid)].update(status=status, at=now(), evidence=evidence)
    write_csv(p, rows, list(rows[0]))


def protected_check():
    d = read_json(RD/'protected_files.json')
    bad = [p for p, h in d['hashes'].items() if not Path(p).exists() or sha(p) != h]
    assert not bad, 'PROTECTED FILE CHANGED: '+str(bad[:10])
    return len(d['hashes'])
