import time, os, shutil
from contextlib import contextmanager, nullcontext
from scripts.optimization_stability_diagnostic.common import *
from scripts.optimization_stability_diagnostic import common as prior

OLD_RD, OLD_CD, OLD_UD = prior.RD, prior.CD, prior.UD
RD, CD, UD = OLD_RD/'precision_v1', OLD_CD/'precision_v1', OLD_UD/'precision_v1'

def task(i,status,evidence):
    p=RD/'task_board.csv'
    rs=list(csv.DictReader(p.open(encoding='utf8'))) if p.exists() else [dict(id=f'D4-{j:02}',status='TODO',evidence='',at=now()) for j in range(10)]
    rs[i].update(status=status,evidence=evidence,at=now());write_csv(p,rs,list(rs[0]))

def used(kind):
    p=RD/f'{kind}_sessions.json'
    return prior.used(kind)+sum(r.get('seconds',max(0,time.time()-r['start_unix'])) for r in (read_json(p) if p.exists() else []))

@contextmanager
def session(kind,name):
    import psutil
    prior.storage();remaining=(10800 if kind=='gpu' else 7200)-used(kind)
    assert remaining>30,'INCOMPLETE_BUDGET'
    with gpu_lock('D4_precision_v1_'+name) if kind=='gpu' else nullcontext():
        p=RD/f'{kind}_sessions.json';rs=read_json(p) if p.exists() else []
        r=dict(name=name,at=now(),start_unix=time.time(),pid=os.getpid(),create_time=psutil.Process().create_time(),status='RUNNING',code_hashes={str(f):sha(f) for f in Path(__file__).parent.glob('*.py')})
        rs.append(r);write_json(p,rs);start=time.monotonic()
        try:yield start+remaining;r['status']='COMPLETE'
        except BaseException:r['status']='INTERRUPTED';raise
        finally:r.update(seconds=time.monotonic()-start,end_at=now());write_json(p,rs)

def protected_check():
    hashes=read_json(RD/'protected_files.json')['hashes']
    bad=[p for p,h in hashes.items() if not Path(p).is_file() or sha(p)!=h]
    assert not bad,str(bad)
    return len(hashes)

storage=prior.storage
