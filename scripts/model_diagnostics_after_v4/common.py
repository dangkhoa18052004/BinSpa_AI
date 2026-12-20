import os,time,csv,json,shutil
from contextlib import contextmanager
from scripts.skin_multicondition_v1.common import ROOT,DATA,LABELS,Path,now,sha,read_json,read_jsonl,write_json,write_csv,jsonl,command,gpu_lock
RD=ROOT/'reports/model_diagnostics_after_v4'
CD=ROOT/'configs/model_diagnostics_after_v4'
UD=ROOT/'runs/model_diagnostics_after_v4'
V4=ROOT/'reports/skin_multicondition_v4'
PLAN=ROOT/'docs/AGENT_DIAGNOSTIC_PLAN_AFTER_V4.md'
def task(i,status,evidence):
 p=RD/'task_board.csv';rs=list(csv.DictReader(p.open(encoding='utf8'))) if p.exists() else [dict(id=f'D{k:02}',status='TODO',evidence='',at=now()) for k in range(12)]
 rs[i].update(status=status,evidence=evidence,at=now());write_csv(p,rs,list(rs[0]))
def storage():
 size=sum(p.stat().st_size for root in [RD,CD,UD,Path(__file__).parent] if root.exists() for p in root.rglob('*') if p.is_file())
 free=shutil.disk_usage(ROOT).free
 assert size<5*2**30 and free>10*2**30,'INCOMPLETE_BUDGET: storage'
 return dict(new_GiB=size/2**30,free_GiB=free/2**30)
def used(kind):
 p=RD/f'{kind}_sessions.json';return sum(r.get('seconds',max(0,time.time()-r['start_unix'])) for r in (read_json(p) if p.exists() else []))
@contextmanager
def session(kind,name):
 import psutil
 storage();limit=10800 if kind=='gpu' else 7200;remaining=limit-used(kind);assert remaining>30,'INCOMPLETE_BUDGET'
 def execute():pass
 from contextlib import nullcontext
 with gpu_lock('D1_'+name) if kind=='gpu' else nullcontext():
  p=RD/f'{kind}_sessions.json';rs=read_json(p) if p.exists() else [];r=dict(name=name,pid=os.getpid(),create_time=psutil.Process().create_time(),at=now(),start_unix=time.time(),status='RUNNING',config_sha256=sha(CD/'protocol.json') if (CD/'protocol.json').exists() else None,code_hashes={str(f):sha(f) for f in Path(__file__).parent.glob('*.py')});rs.append(r);write_json(p,rs);start=time.monotonic()
  try:yield start+remaining;r['status']='COMPLETE'
  except BaseException:r['status']='INTERRUPTED';raise
  finally:r.update(seconds=time.monotonic()-start,end_at=now());write_json(p,rs)
def protected_check():
 rs=read_json(RD/'protected_files.json')['hashes'];bad=[p for p,h in rs.items() if not Path(p).is_file() or sha(p)!=h];assert not bad,str(bad);return len(rs)
