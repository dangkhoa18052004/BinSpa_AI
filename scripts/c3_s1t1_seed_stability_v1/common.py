import gc
import hashlib
import json
import shutil
import subprocess
import time
from pathlib import Path
from scripts.skin_multicondition_v1.common import ROOT, DATA, LABELS, now, sha, read_json, read_jsonl, write_json, write_csv, jsonl

VERSION='c3_s1t1_seed_stability_v1'
CF,RF,UF,CODE=[ROOT/x/VERSION for x in ('configs','reports','runs','scripts')]
OLD=ROOT/'reports/c3_inference_policy_v1'
NB=ROOT/'scripts/nb2_rfdetr_context_v1'
INIT=ROOT/'models/skin_multicondition_v1/pretrained/rf-detr-small.pth'
INIT_SHA='d81979a9213a2109345158ce9232668df4c1ae52e9b8db3f2ec0a8cbad959b33'
LIMITS=dict(gpu_seconds=43200,cpu_seconds=10800,new_bytes=6*2**30,reserve_bytes=15*2**30)
FOLDS=ROOT/'reports/skin_multicondition_v3_1/fold_manifest.json'

def digest(v):
    return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def storage():
    n=sum(p.stat().st_size for d in (CF,RF,UF,CODE) for p in d.rglob('*') if p.is_file())
    f=shutil.disk_usage(ROOT).free
    assert n<=LIMITS['new_bytes'] and f>=LIMITS['reserve_bytes'],'INCOMPLETE_RESOURCE: disk budget/reserve'
    return dict(new_bytes=n,free_bytes=f)

def protected_check():
    hh=read_json(RF/'protected_files.json')['hashes']
    bad=[p for p,h in hh.items() if sha(ROOT/p)!=h]
    assert not bad,bad
    return dict(status='UNCHANGED',files=len(hh))

def used_gpu():
    return sum(x['seconds'] for x in read_json(RF/'gpu_sessions.json'))
