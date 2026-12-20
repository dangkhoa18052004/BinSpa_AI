import os
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ.setdefault('OMP_NUM_THREADS','4')
os.environ.setdefault('MKL_NUM_THREADS','4')
import hashlib
import json
import shutil
import time
from contextlib import contextmanager
from scripts.skin_multicondition_v1.common import ROOT,DATA,LABELS,Path,now,sha,read_json,read_jsonl,write_json,write_csv,jsonl

VERSION='c3_inference_policy_v1'
CF,RF,CODE=[ROOT/x/VERSION for x in ['configs','reports','scripts']]
OLD=ROOT/'reports/c3_nb2_b0_nodule_v1'
NB=ROOT/'reports/nb2_rfdetr_context_v1/continuation_01'
FOLDS=ROOT/'reports/skin_multicondition_v3_1/fold_manifest.json'
POLICIES=['S0T0','S1T0','S0T1','S1T1']
SYSTEMS=['C3','C2']
EPS=1e-12
LIMITS=dict(CPU_wall_seconds=7200,CPU_process_seconds=7200,artifact_bytes=2**30,GPU_seconds=0)

def digest(v):return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def storage():
    n=sum(p.stat().st_size for d in [CF,RF,CODE] for p in d.rglob('*') if p.is_file())
    assert n<=2**30,'RESOURCE_NOT_READY: artifact1GiB'
    return dict(new_bytes=n,free_bytes=shutil.disk_usage(ROOT).free)
def assert_locked():
    lock=read_json(RF/'protocol_lock.json');assert lock['status']=='LOCKED'
    for p,h in lock['hashes'].items():assert sha(ROOT/p)==h,p
    return lock
def protected_check():
    d=read_json(RF/'protected_files.json');bad=[p for p,h in d['hashes'].items() if sha(ROOT/p)!=h]
    assert not bad,bad[:8]
    return dict(status='UNCHANGED',files=len(d['hashes']))
@contextmanager
def session(name):
    p=RF/'cpu_sessions.json';rows=read_json(p) if p.exists() else []
    wall=sum(r['wall_seconds'] for r in rows);cpu=sum(r['CPU_process_seconds'] for r in rows)
    t=time.perf_counter();ct=time.process_time();row=dict(name=name,at=now(),status='RUNNING');rows.append(row)
    def check():
        assert wall+time.perf_counter()-t<7200 and cpu+time.process_time()-ct<7200,'CPU budget exceeded'
        storage()
    try:yield check;row['status']='COMPLETE'
    except BaseException as ex:row.update(status='FAILED',error=repr(ex));raise
    finally:
        row.update(wall_seconds=time.perf_counter()-t,CPU_process_seconds=time.process_time()-ct,finished_at=now());write_json(p,rows)
