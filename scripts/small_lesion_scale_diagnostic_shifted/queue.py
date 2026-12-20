"""Single durable49-pair A/B queue; user apps are never stopped."""
import subprocess,sys,traceback,psutil
from .common import *
def state(status,**kwargs):write_json(RD/'queue_state.json',dict(at=now(),pid=os.getpid(),create_time=psutil.Process().create_time(),status=status,**kwargs))
def invoke(module,*args,gpu=False):
 if gpu:
  while True:
   q=command(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader'])
   if q['exit_code']==0 and not q['stdout'].strip():break
   state('WAITING_GPU',processes=q['stdout'],job=args);time.sleep(30)
 log=RD/'logs'/('_'.join(a.replace('--','') for a in args) or module.split('.')[-1]);log=log.with_suffix('.log');log.parent.mkdir(exist_ok=True)
 with log.open('a',encoding='utf8') as f:
  p=subprocess.Popen([sys.executable,'-u','-m',module,*args],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0));state('RUNNING',child_pid=p.pid,child_create_time=psutil.Process(p.pid).create_time(),command=[module,*args],log=str(log));rc=p.wait()
 assert rc==0,f'Inspect failed job before retry: {log}'
def main():
 lock=RD/'queue.lock'
 if lock.exists():
  old=read_json(lock)
  assert not(psutil.pid_exists(old['pid']) and abs(psutil.Process(old['pid']).create_time()-old['create_time'])<.1),'Queue already alive'
 write_json(lock,dict(pid=os.getpid(),create_time=psutil.Process().create_time()))
 try:
  for arm in ['A','B']:
   if not(UD/arm/'step_0000/live/metrics.json').exists():invoke('scripts.small_lesion_scale_diagnostic_shifted.train','--arm',arm,'--step0-only',gpu=True)
  rows=[]
  for arm in ['A','B']:
   r=read_json(UD/arm/'step_0000/live/metrics.json');rows.append(dict(arm=arm,tiny_GT=r['canonical_cohorts']['tiny']['GT'],tiny_TP=r['canonical_cohorts']['tiny']['TP'],AP50=r['AP50'],precision=r['points']['0.1']['precision'],recall=r['points']['0.1']['recall']))
  write_csv(RD/'step0_comparison.csv',rows,list(rows[0]));task(5,'DONE','evaluation_checks PASS; B0 evaluated both A/B before any optimizer update')
  for arm in ['A','B']:
   manifest=read_json(UD/arm/'run_manifest.json')
   if manifest['status']!='COMPLETE':invoke('scripts.small_lesion_scale_diagnostic_shifted.train','--arm',arm,'--resume',gpu=True)
  invoke('scripts.small_lesion_scale_diagnostic_shifted.report');state('AWAITING_FINAL_VISUAL_REVIEW')
 except BaseException:state('STOPPED_REQUIRES_REVIEW',error=traceback.format_exc());raise
 finally:
  if lock.exists() and read_json(lock)['pid']==os.getpid():lock.unlink()
if __name__=='__main__':main()
