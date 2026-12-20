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

VERSION='c3_nb2_b0_nodule_v1'
CF,RF,CODE=[ROOT/d/VERSION for d in ['configs','reports','scripts']]
NB=ROOT/'reports/nb2_rfdetr_context_v1/continuation_01'
NBU=ROOT/'runs/nb2_rfdetr_context_v1/continuation_01'
C2=ROOT/'reports/c2_ft2_b0_routing_v1'
FOLDS=ROOT/'reports/skin_multicondition_v3_1/fold_manifest.json'
SIX=[0,1,2,3,5,6]
EPS=1e-12
LIMITS=dict(CPU_wall_seconds=7200,CPU_process_seconds=7200,artifact_bytes=2**30,GPU_seconds=0)
RAW_DIRS=dict(NB2=NBU/'raw/NB2',FT2=ROOT/'runs/c2_ft2_b0_routing_v1/raw/FT2',B0=ROOT/'runs/post_pilot_inference_audit_v1/P1/B0')
CORE_FIELDS=['bbox_xyxy','class_id','label','detector_score','tile_id']

def digest(v):return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def storage():
    size=sum(p.stat().st_size for d in [CF,RF,CODE] for p in d.rglob('*') if p.is_file())
    assert size<=LIMITS['artifact_bytes'],'RESOURCE_NOT_READY: artifact1GiB'
    return dict(new_bytes=size,free_bytes=shutil.disk_usage(ROOT).free)

def assert_locked():
    lock=read_json(RF/'protocol_lock.json');assert lock['status']=='LOCKED'
    for p,h in lock['hashes'].items():assert sha(ROOT/p)==h,p
    return lock

def protected_check():
    d=read_json(RF/'protected_files.json')
    bad=[p for p,h in d['hashes'].items() if sha(ROOT/p)!=h]
    assert not bad,'protected source changed: '+str(bad[:8])
    return dict(status='UNCHANGED',files=len(d['hashes']))

@contextmanager
def session(name):
    RF.mkdir(parents=True,exist_ok=True)
    p=RF/'cpu_sessions.json';rows=read_json(p) if p.exists() else []
    wall=sum(x['wall_seconds'] for x in rows);cpu=sum(x['CPU_process_seconds'] for x in rows)
    assert wall<7200 and cpu<7200
    t=time.perf_counter();ct=time.process_time()
    r=dict(name=name,at=now(),status='RUNNING');rows.append(r)
    def check():
        assert wall+time.perf_counter()-t<7200,'CPU wall budget exceeded'
        assert cpu+time.process_time()-ct<7200,'CPU process budget exceeded'
        storage()
    try:
        yield check
        r['status']='COMPLETE'
    except BaseException as ex:
        r.update(status='FAILED',error=repr(ex));raise
    finally:
        r.update(wall_seconds=time.perf_counter()-t,CPU_process_seconds=time.process_time()-ct,finished_at=now())
        write_json(p,rows)

def core_record(r):
    return dict(image_id=r['image_id'],image_size=r['image_size'],predictions=[{k:p[k] for k in CORE_FIELDS} for p in r['predictions']])
