import hashlib
import json
import shutil
import subprocess
import time
from pathlib import Path
from scripts.skin_multicondition_v1.common import ROOT, DATA, LABELS, now, sha, read_json, read_jsonl, write_json, write_csv, jsonl

VERSION = 'nb2_rfdetr_context_v1'
CF, RF, UF, CODE = [ROOT / x / VERSION for x in ('configs', 'reports', 'runs', 'scripts')]
FT2C = ROOT/'configs/ft2_shifted_context_v1'
INIT = ROOT/'models/skin_multicondition_v1/pretrained/rf-detr-small.pth'
INIT_SHA = 'd81979a9213a2109345158ce9232668df4c1ae52e9b8db3f2ec0a8cbad959b33'
PRIMARY = [0, 1, 2, 3, 5, 6]
B0_CLASSES = [4, 7]
LIMITS = dict(gpu_seconds=21600, cpu_seconds=7200, new_bytes=6*2**30, reserve_bytes=15*2**30)

def storage():
    n = sum(p.stat().st_size for d in (CF, RF, UF, CODE) for p in d.rglob('*') if p.is_file())
    f = shutil.disk_usage(ROOT).free
    assert n <= LIMITS['new_bytes'] and f >= LIMITS['reserve_bytes'], 'RESOURCE_NOT_READY: disk'
    return dict(new_bytes=n, free_bytes=f)

def snapshot():
    files = subprocess.check_output(['git', 'ls-files', '-m'], cwd=ROOT, text=True).splitlines()
    return {p: sha(ROOT/p) for p in files}

def protected_check():
    d = read_json(RF/'protected_files.json')
    bad = [p for p, h in d['hashes'].items() if sha(ROOT/p) != h]
    assert not bad, f'protected files changed: {bad}'
    return dict(status='UNCHANGED', files=len(d['hashes']))

def digest(v):
    return hashlib.sha256(json.dumps(v, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
