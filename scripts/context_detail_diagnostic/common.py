import os,time,json,csv,shutil
from contextlib import contextmanager
from scripts.skin_multicondition_v1.common import ROOT,DATA,LABELS,Path,now,sha,read_json,read_jsonl,write_json,write_csv,jsonl,command,gpu_lock
RD=ROOT/'reports/context_detail_diagnostic'
CD=ROOT/'configs/context_detail_diagnostic'
UD=ROOT/'runs/context_detail_diagnostic'
D2R=ROOT/'reports/small_lesion_scale_diagnostic/shifted_windows_v1'
D2C=ROOT/'configs/small_lesion_scale_diagnostic/shifted_windows_v1'
D2U=ROOT/'runs/small_lesion_scale_diagnostic/shifted_windows_v1'
WEIGHTS=ROOT/'models/candidates/skin_multicondition_v1_rr1/detector.pt'
PLAN=ROOT/'docs/AGENT_DIAGNOSTIC_PLAN_D3_CONTEXT_DETAIL.md'
def task(i,status,evidence):
 p=RD/'task_board.csv';rs=list(csv.DictReader(p.open(encoding='utf8'))) if p.exists() else [dict(id=f'D3-{j:02}',status='TODO',evidence='',at=now()) for j in range(10)]
 rs[i].update(status=status,evidence=evidence,at=now());write_csv(p,rs,list(rs[0]))
def storage(projected=0):
 size=sum(p.stat().st_size for root in [RD,CD,UD,Path(__file__).parent] if root.exists() for p in root.rglob('*') if p.is_file());free=shutil.disk_usage(ROOT).free
 assert size/2**30+projected<=5 and free/2**30-projected>=10,'INCOMPLETE_BUDGET disk'
 return dict(new_GiB=size/2**30,free_GiB=free/2**30)
def used(kind):
 p=RD/f'{kind}_sessions.json';return sum(r.get('seconds',max(0,time.time()-r['start_unix'])) for r in (read_json(p) if p.exists() else []))
@contextmanager
def session(kind,name):
 import psutil
 from contextlib import nullcontext
 storage();remaining=(10800 if kind=='gpu' else 7200)-used(kind);assert remaining>30,'INCOMPLETE_BUDGET'
 with gpu_lock('D3_'+name) if kind=='gpu' else nullcontext():
  p=RD/f'{kind}_sessions.json';rs=read_json(p) if p.exists() else [];r=dict(name=name,at=now(),start_unix=time.time(),pid=os.getpid(),create_time=psutil.Process().create_time(),status='RUNNING',code_hashes={str(f):sha(f) for f in Path(__file__).parent.glob('*.py')});rs.append(r);write_json(p,rs);start=time.monotonic()
  try:yield start+remaining;r['status']='COMPLETE'
  except BaseException:r['status']='INTERRUPTED';raise
  finally:r.update(seconds=time.monotonic()-start,end_at=now());write_json(p,rs)
def protected_check():
 h=read_json(RD/'protected_files.json')['hashes'];bad=[p for p,v in h.items() if not Path(p).is_file() or sha(p)!=v];assert not bad,str(bad);return len(h)
