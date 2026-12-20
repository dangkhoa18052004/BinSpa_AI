import csv
import os
import shutil
import time
from contextlib import contextmanager
from scripts.skin_multicondition_v1.common import ROOT, DATA, LABELS, GROUPS, Path, now, sha, read_json, read_jsonl, write_json, write_csv, jsonl, gpu_lock, command

REPORT = ROOT/'reports/skin_multicondition_v3'
CONFIG = ROOT/'configs/skin_multicondition_v3'
RUNS = ROOT/'runs/skin_multicondition_v3'
DERIVED = ROOT/'datasets/skin_multicondition_v3'
PLAN = ROOT/'docs/AGENT_EXECUTION_PLAN_SKIN_MULTICONDITION_V3.md'
WEIGHTS = ROOT/'models/candidates/skin_multicondition_v1_rr1/detector.pt'
V2 = ROOT/'reports/skin_multicondition_v2'

def task(index, status, evidence, next_action=''):
    p=REPORT/'task_board.csv'
    rows=list(csv.DictReader(p.open(encoding='utf8'))) if p.exists() else [dict(task_id=f'V3-{i:02}',status='TODO',evidence='',next_action='',updated_at=now()) for i in range(18)]
    rows[index].update(status=status,evidence=evidence,next_action=next_action,updated_at=now())
    write_csv(p,rows,list(rows[0]))

def storage_gate(projected_gib=1):
    roots=[REPORT,CONFIG,RUNS,DERIVED,ROOT/'models/candidates/skin_multicondition_v3']
    size=sum(p.stat().st_size for r in roots if r.exists() for p in r.rglob('*') if p.is_file())
    free=shutil.disk_usage(ROOT).free
    assert free >= (10+projected_gib)*1024**3, 'Reserve disk gate; no automatic cleanup'
    assert size+projected_gib*1024**3 <= 15*1024**3, 'V3 artifact budget gate'
    return dict(free_GiB=free/1024**3,new_GiB=size/1024**3)

def protected_check():
    saved=read_json(REPORT/'protected_files.json')['hashes']
    changed=[p for p,d in saved.items() if not Path(p).is_file() or sha(p)!=d]
    assert not changed, f'Protected artifacts changed: {changed}'
    return len(saved)

def budget_used():
    p=REPORT/'gpu_sessions.json'
    rows=read_json(p) if p.exists() else []
    return sum(r.get('seconds', max(0,time.time()-r['start_unix'])) for r in rows)

@contextmanager
def gpu_session(name):
    storage_gate();remaining=86400-budget_used()
    assert remaining>120, '24 GPU-hour V3 budget exhausted'
    with gpu_lock(name):
        path=REPORT/'gpu_sessions.json';rows=read_json(path) if path.exists() else []
        # An unfinished session after a crash is conservatively charged through restart.
        for r in rows:
            if 'seconds' not in r:
                r.update(seconds=max(0,time.time()-r['start_unix']),status='CRASH_ACCOUNTED_CONSERVATIVELY')
        row=dict(name=name,pid=os.getpid(),at=now(),start_unix=time.time(),status='RUNNING')
        rows.append(row);write_json(path,rows)
        try: yield time.monotonic()+remaining
        finally:
            row.update(seconds=time.time()-row['start_unix'],status='FINISHED',ended_at=now());write_json(path,rows)
