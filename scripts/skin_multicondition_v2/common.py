import csv
import shutil
from pathlib import Path
from scripts.skin_multicondition_v1.common import ROOT, DATA, LABELS, GROUPS, now, sha, read_json, read_jsonl, write_json, write_csv, jsonl, gpu_lock, command

REPORT=ROOT/'reports/skin_multicondition_v2'
CONFIG=ROOT/'configs/skin_multicondition_v2'
RUNS=ROOT/'runs/skin_multicondition_v2'
PLAN=ROOT/'docs/AGENT_EXECUTION_PLAN_SKIN_MULTICONDITION_V2.md'
V1=ROOT/'reports/skin_multicondition_v1'
BUNDLE=ROOT/'models/candidates/skin_multicondition_v1_rr1/bundle.json'


def task(tid,status,evidence,next_action='',blockers=''):
    path=REPORT/'task_board.csv'
    if path.exists():
        with path.open(encoding='utf-8') as stream: rows=list(csv.DictReader(stream))
    else:
        rows=[dict(task_id=f'V{i:02}',owner='single agent',status='NOT_STARTED',self_check_status='PENDING',
                   source_plan_sha256=sha(PLAN),output_paths='',evidence='',blockers='',next_action='',updated_at=now()) for i in range(14)]
    r=next(r for r in rows if r['task_id']==tid)
    r.update(status=status,self_check_status='PASS' if status=='DONE' else 'PENDING',evidence=evidence,
             output_paths=evidence,next_action=next_action,blockers=blockers,updated_at=now())
    write_csv(path,rows,list(rows[0]))


def storage_gate():
    free=shutil.disk_usage(ROOT).free
    # <=10 GiB of new artifacts plus 10 GiB reserve. Prefer 25 GiB.
    if free<20*1024**3:
        raise RuntimeError(f'V2 GPU/write gate: E free {free/1024**3:.2f} GiB < 20 GiB projected+reserve; no automatic cleanup')
    return free


def protected_check():
    saved=read_json(REPORT/'protected_files.json')
    changed=[p for p,digest in saved['hashes'].items() if not Path(p).exists() or sha(p)!=digest]
    assert not changed, f'Protected v1/source/serving changed: {changed}'
    return True
