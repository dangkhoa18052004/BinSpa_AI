import os,time,csv,shutil
from contextlib import contextmanager,nullcontext
from scripts.skin_multicondition_v1.common import ROOT,DATA,LABELS,Path,now,sha,read_json,read_jsonl,write_json,write_csv,jsonl,command,gpu_lock
RD=ROOT/'reports/full_train_lr_pilot_v1'
CD=ROOT/'configs/full_train_lr_pilot_v1'
UD=ROOT/'runs/full_train_lr_pilot_v1'
B0=ROOT/'models/candidates/skin_multicondition_v1_rr1/detector.pt'
PROTECTED=[4,6,7]
THRESHOLDS=[.13427734375,.1370849609375,.20556640625,.25390625,.22265625,.259765625,.1949462890625,.052032470703125]
LIMITS=dict(GPU_seconds=43200,CPU_seconds=28800,artifact_GiB=32,reserve_GiB=15)

def storage():
    size=sum(p.stat().st_size for root in [RD,CD,UD,Path(__file__).parent] if root.exists() for p in root.rglob('*') if p.is_file())
    free=shutil.disk_usage(ROOT).free/2**30
    assert size/2**30<=LIMITS['artifact_GiB'] and free>=LIMITS['reserve_GiB'],'INCOMPLETE_RESOURCE disk'
    return dict(new_GiB=size/2**30,free_GiB=free)

def used(kind):
    p=RD/f'{kind}_sessions.json'
    return sum(r['seconds'] if 'seconds' in r else time.time()-r['start_unix'] for r in (read_json(p) if p.exists() else []))

@contextmanager
def session(kind,name):
    import psutil
    storage();remain=LIMITS[kind.upper()+'_seconds']-used(kind);assert remain>60,'INCOMPLETE_BUDGET'
    with gpu_lock('full_train_lr_pilot_'+name) if kind=='gpu' else nullcontext():
        p=RD/f'{kind}_sessions.json';rows=read_json(p) if p.exists() else []
        r=dict(name=name,pid=os.getpid(),create_time=psutil.Process().create_time(),at=now(),start_unix=time.time(),status='RUNNING');rows.append(r);write_json(p,rows);t=time.monotonic()
        try:yield t+remain;r['status']='COMPLETE'
        except BaseException:r['status']='INTERRUPTED';raise
        finally:r.update(seconds=time.monotonic()-t,end_at=now());write_json(p,rows)

def task(n,status,evidence):
    p=RD/'task_board.csv';rows=list(csv.DictReader(p.open(encoding='utf8'))) if p.exists() else [dict(task=str(i),status='TODO',evidence='',at=now()) for i in range(10)]
    rows[n].update(status=status,evidence=evidence,at=now());write_csv(p,rows,list(rows[0]))

def protected_check():
    hashes=read_json(RD/'protected_files.json')['hashes'];bad=[p for p,h in hashes.items() if not Path(p).exists() or sha(p)!=h];assert not bad,str(bad);return len(hashes)
