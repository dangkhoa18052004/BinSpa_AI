import hashlib
import json
import time
from pathlib import Path
from scripts.skin_multicondition_v1.common import ROOT,DATA,LABELS,now,sha,read_json,read_jsonl,write_json,write_csv,jsonl

VERSION='c3_s1t1_local_demo_v1'
CF,RF,UF,CODE=[ROOT/p/VERSION for p in ['configs','reports','runs','scripts']]
APP=ROOT/'api/candidates'/VERSION
STABILITY=ROOT/'reports/c3_s1t1_seed_stability_v1/continuation_01'
POLICY=ROOT/'reports/c3_inference_policy_v1'
B0=ROOT/'models/candidates/skin_multicondition_v1_rr1/detector.pt'
B0_SHA='fcf6a55130ff32db9ec92594f87f5eba4e6ced9725d7619e9b749add7c00709d'
SEEDS=[2026,43,44]
VI=['Mụn đầu trắng','Mụn đầu đen','Sẩn viêm','Mụn mủ','Nốt mụn','Nám','Sẹo lõm','Sẹo phì đại']
STATEMENT='Bản nghiên cứu C3 S1T1 · SEED_SENSITIVE · Chưa xác nhận độc lập trên selfie. Điểm mô hình không phải xác suất đúng.'

def checkpoint(s):
    if s==2026:return ROOT/'runs/nb2_rfdetr_context_v1/continuation_01/train/final_EMA.pt'
    return ROOT/f'runs/c3_s1t1_seed_stability_v1/continuation_01/seed{s}/train/final_EMA.pt'

def raw_dir(s):
    if s==2026:return ROOT/'runs/nb2_rfdetr_context_v1/continuation_01/raw/NB2'
    return ROOT/f'runs/c3_s1t1_seed_stability_v1/continuation_01/seed{s}/raw/NB2'

def research_records(s):
    return STABILITY/f'seed{s}/predictions.jsonl'

def full_result(s):
    if s==2026:return POLICY/'threshold_search/C3_S1T1_full/result.json'
    return STABILITY/f'seed{s}/threshold_search/T1_full/result.json'

def t0_result(s):
    if s==2026:return POLICY/'threshold_search/C3_S1T0_full/result.json'
    return STABILITY/f'seed{s}/threshold_search/T0_full/result.json'

def protect():
    hh=read_json(RF/'protected_files.json')['hashes']
    bad=[p for p,h in hh.items() if sha(ROOT/p)!=h]
    assert not bad,bad
    return dict(status='UNCHANGED',files=len(hh))
