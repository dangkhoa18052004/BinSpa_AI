import os
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ.setdefault('OMP_NUM_THREADS','4')
import csv
import hashlib
import json
import shutil
import time
from contextlib import contextmanager
from scripts.skin_multicondition_v1.common import ROOT,DATA,LABELS,GROUPS,Path,now,sha,read_json,read_jsonl,write_json,write_csv,jsonl,command

REPORT=ROOT/'reports/skin_multicondition_v3_1'
CONFIG=ROOT/'configs/skin_multicondition_v3_1'
PLAN=ROOT/'docs/AGENT_EXECUTION_PLAN_SKIN_MULTICONDITION_V3_1.md'
V3=ROOT/'reports/skin_multicondition_v3'
PROTECTED=[4,6,7]
SIZES=['lt8px','8_16px','16_32px','ge32px']

def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def task(i,status,evidence,next_action=''):
    p=REPORT/'task_board.csv'
    rows=list(csv.DictReader(p.open(encoding='utf8'))) if p.exists() else [dict(task_id=f'T{k:02}',status='TODO',evidence='',next_action='',updated_at=now()) for k in range(13)]
    rows[i].update(status=status,evidence=evidence,next_action=next_action,updated_at=now());write_csv(p,rows,list(rows[0]))

def storage():
    size=sum(p.stat().st_size for r in [REPORT,CONFIG,ROOT/'scripts/skin_multicondition_v3_1'] if r.exists() for p in r.rglob('*') if p.is_file())
    assert size<=2*1024**3,'V3.1 new artifact budget2GiB exceeded'
    return dict(new_GiB=size/1024**3,free_GiB=shutil.disk_usage(ROOT).free/1024**3)

def protected_check():
    hashes=read_json(REPORT/'protected_files.json')['hashes'];changed=[p for p,h in hashes.items() if not Path(p).exists() or sha(p)!=h]
    assert not changed,f'Protected source changed: {changed}'
    return len(hashes)

def spent():
    p=REPORT/'analysis_sessions.json'
    return sum(r.get('seconds',max(0,time.time()-r['start'])) for r in (read_json(p) if p.exists() else []))

@contextmanager
def session(name):
    for p in [REPORT,CONFIG]:p.mkdir(parents=True,exist_ok=True)
    remaining=14400-spent();assert remaining>1,'INCOMPLETE_BUDGET: four-hour analysis cap'
    p=REPORT/'analysis_sessions.json';rows=read_json(p) if p.exists() else []
    for r in rows:
        if 'seconds' not in r:r.update(seconds=max(0,time.time()-r['start']),status='INTERRUPTED_CONSERVATIVE_ACCOUNTING')
    row=dict(name=name,start=time.time(),at=now(),pid=os.getpid(),status='RUNNING');rows.append(row);write_json(p,rows)
    try:yield time.monotonic()+remaining
    finally:row.update(seconds=time.time()-row['start'],status='FINISHED');write_json(p,rows)

def load_inputs():
    from scripts.skin_multicondition_v1.recall_recovery import capped
    m=read_json(REPORT/'input_manifest.json');coco=read_json(m['annotations'])
    return coco,{name:capped(read_jsonl(row['predictions']),500) for name,row in m['models'].items()},m

def subset(coco,records,ids):
    ids=set(ids)
    return dict(coco,images=[r for r in coco['images'] if r['id'] in ids],annotations=[a for a in coco['annotations'] if a['image_id'] in ids]),[r for r in records if r['image_id'] in ids]
