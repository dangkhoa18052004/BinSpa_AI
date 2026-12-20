"""One durable D3 queue, safely attaching to an already authorized M job."""
import subprocess,sys,psutil,traceback
from .common import *
def state(status,**extra):write_json(RD/'queue_state.json',dict(at=now(),status=status,pid=os.getpid(),create_time=psutil.Process().create_time(),**extra))
def alive(pid,created):
 try:return abs(psutil.Process(pid).create_time()-created)<.1
 except psutil.NoSuchProcess:return False
def invoke(module,*args,gpu=False):
 if gpu:
  while True:
   q=command(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader'])
   if q['exit_code']==0 and not q['stdout'].strip():break
   state('WAITING_GPU',processes=q['stdout'],next_job=[module,*args]);time.sleep(30)
 log=RD/'logs'/f"{module.split('.')[-1]}_{'_'.join(args)}.log";log.parent.mkdir(exist_ok=True)
 with log.open('a',encoding='utf8') as f:
  child=subprocess.Popen([sys.executable,'-u','-m',module,*args],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0));state('RUNNING',job=[module,*args],child_pid=child.pid,child_create_time=psutil.Process(child.pid).create_time(),log=str(log));rc=child.wait()
 assert rc==0,f'Job failed{rc}: {log}'
def main():
 p=RD/'queue.lock'
 if p.exists():
  old=read_json(p);assert not alive(old['pid'],old['create_time']),'D3 queue already alive'
 write_json(p,dict(pid=os.getpid(),create_time=psutil.Process().create_time()))
 try:
  pre=read_json(RD/'pre_M_decision.json')
  if pre['decision']=='RUN_M':
   manifest=UD/'M/run_manifest.json'
   if manifest.exists():
    m=read_json(manifest)
    while m['status']=='RUNNING' and alive(m['pid'],m['create_time']):
     state('ATTACHED_TO_M',M_pid=m['pid'],M_create_time=m['create_time']);time.sleep(30);m=read_json(manifest)
    assert m['status']=='COMPLETE','M needs inspection/resume; never launch another recipe'
   else:invoke('scripts.context_detail_diagnostic.mixed_train',gpu=True)
   if not(RD/'common_canvas_metrics_M.csv').exists():invoke('scripts.context_detail_diagnostic.inference','canvas_M')
  if not(RD/'performance.json').exists():invoke('scripts.context_detail_diagnostic.performance',gpu=True)
  invoke('scripts.context_detail_diagnostic.report');state('AWAITING_FINAL_VISUAL_REVIEW')
 except BaseException:state('STOPPED_REQUIRES_REVIEW',error=traceback.format_exc());raise
 finally:
  if p.exists() and read_json(p)['pid']==os.getpid():p.unlink()
if __name__=='__main__':main()
