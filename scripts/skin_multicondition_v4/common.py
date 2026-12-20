import csv
import hashlib
import json
import os
import shutil
import time
from contextlib import contextmanager
from scripts.skin_multicondition_v1.common import ROOT, DATA, LABELS, GROUPS, Path, now, sha, read_json, read_jsonl, write_json, write_csv, jsonl, gpu_lock, command

REPORT = ROOT/'reports/skin_multicondition_v4'
CONFIG = ROOT/'configs/skin_multicondition_v4'
RUNS = ROOT/'runs/skin_multicondition_v4'
WEIGHTS = ROOT/'models/candidates/skin_multicondition_v1_rr1/detector.pt'
PLAN = ROOT/'docs/AGENT_EXECUTION_PLAN_SKIN_MULTICONDITION_V4.md'
PROTECTED = [4,6,7]
SIZES = ['lt8px','8_16px','16_32px','ge32px']
THRESHOLDS = [.13427734375,.1370849609375,.20556640625,.25390625,.22265625,.259765625,.1949462890625,.052032470703125]

def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def task(i,status,evidence,next_action=''):
    p=REPORT/'task_board.csv'
    rows=list(csv.DictReader(p.open(encoding='utf8'))) if p.exists() else [dict(task_id=f'V4-{k:02}',status='TODO',evidence='',next_action='',updated_at=now()) for k in range(16)]
    rows[i].update(status=status,evidence=evidence,next_action=next_action,updated_at=now())
    write_csv(p,rows,list(rows[0]))

def storage(projected=.3):
    roots=[REPORT,CONFIG,RUNS,ROOT/'models/candidates/skin_multicondition_v4',ROOT/'scripts/skin_multicondition_v4']
    size=sum(p.stat().st_size for r in roots if r.exists() for p in r.rglob('*') if p.is_file())
    free=shutil.disk_usage(ROOT).free
    assert free/2**30>=10+projected,'BLOCKED_RESOURCE: disk reserve'
    assert size/2**30+projected<=12,'INCOMPLETE_BUDGET: artifact cap'
    return dict(new_GiB=size/2**30,free_GiB=free/2**30)

def protected_check():
    hashes=read_json(REPORT/'protected_files.json')['hashes']
    changed=[p for p,h in hashes.items() if not Path(p).is_file() or sha(p)!=h]
    assert not changed,f'Protected files changed: {changed}'
    return len(hashes)

def budget_used():
    p=REPORT/'gpu_sessions.json'
    return sum(r.get('seconds',max(0,time.time()-r['start_unix'])) for r in (read_json(p) if p.exists() else []))

@contextmanager
def gpu_session(name):
    import psutil
    storage();remaining=43200-budget_used()
    assert remaining>120,'INCOMPLETE_BUDGET: 12 GPU-hour cap'
    with gpu_lock('v4_'+name):
        p=REPORT/'gpu_sessions.json';rows=read_json(p) if p.exists() else []
        row=dict(name=name,pid=os.getpid(),create_time=psutil.Process().create_time(),start_unix=time.time(),at=now(),status='RUNNING')
        rows.append(row);write_json(p,rows);start=time.monotonic()
        try:
            yield start+remaining
            row['status']='COMPLETE'
        except BaseException:
            row['status']='INTERRUPTED';raise
        finally:
            row.update(seconds=time.monotonic()-start,finished_at=now());write_json(p,rows)
