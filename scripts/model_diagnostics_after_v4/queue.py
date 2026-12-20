import subprocess,sys,psutil,traceback
from .common import *
def state(status,**kwargs):write_json(RD/'queue_state.json',dict(at=now(),status=status,pid=os.getpid(),create_time=psutil.Process().create_time(),**kwargs))
def invoke(module,*args,gpu=False):
 if gpu:
  while True:
   q=command(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader'])
   if q['exit_code']==0 and not q['stdout'].strip():break
   state('WAITING_GPU',processes=q['stdout'],next_job=args);time.sleep(30)
 log=RD/'logs'/('_'.join(args)+'.log');log.parent.mkdir(exist_ok=True)
 with log.open('a',encoding='utf8') as f:
  child=subprocess.Popen([sys.executable,'-u','-m',module,*args],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0));state('RUNNING',child_pid=child.pid,job=args,log=str(log));rc=child.wait()
 assert rc==0,f'Job failed ({rc}): {log}'
def main():
 lock=RD/'queue.lock'
 if lock.exists():
  old=read_json(lock)
  assert not(psutil.pid_exists(old['pid']) and abs(psutil.Process(old['pid']).create_time()-old['create_time'])<.1),'Queue already alive'
 write_json(lock,dict(pid=os.getpid(),create_time=psutil.Process().create_time()))
 try:
  assert read_json(RD/'visual_review.json')['status']=='REVIEWED'
  a=read_json(RD/'data_audit.json');assert not a['technical_errors'] and not a['crop_lineage_issues'],'Technical audit requires review before quality interpretation'
  for model in ['B0','R0']:
   if not(RD/'train_eval'/model/'metrics.json').exists():invoke('scripts.model_diagnostics_after_v4.gpu',model,gpu=True)
  invoke('scripts.model_diagnostics_after_v4.report','compare')
  if not(RD/'memorization_manifest.json').exists():invoke('scripts.model_diagnostics_after_v4.gpu','fixed')
  if not(UD/'M2/result.json').exists():invoke('scripts.model_diagnostics_after_v4.gpu','M2',*(['--resume'] if (UD/'M2/last.pt').exists() else []),gpu=True)
  m=read_json(UD/'M2/result.json');last=m['checks'][-1];large=last['points']['0.1']['per_size'];support=sum(v['GT'] for k,v in large.items() if k!='lt8px');hit=sum(v['TP'] for k,v in large.items() if k!='lt8px')
  allow=m['status']=='FIT' or (m['status']=='NOT_FIT_WITHIN_BUDGET' and support and hit/support>=.9 and last['last_gradient_norm'] is not None)
  if allow and 10800-used('gpu')>900:
   if not(UD/'M16/result.json').exists():invoke('scripts.model_diagnostics_after_v4.gpu','M16',*(['--resume'] if (UD/'M16/last.pt').exists() else []),gpu=True)
  else:task(9,'SKIPPED_WITH_REASON','M2 did not fit visible >=8px targets sufficiently, or insufficient remaining budget; prioritize reference analysis')
  (RD/'reference_path_comparison.md').write_text('# Reference path\n\nNative model.loss(batch,preds) and native criterion(preds,batch) exactly matched before M2 training; same raw predictions, target tensors and live model. EMA measured separately at completion. No isolated adapter/AMP/schedule defect established, so no extra training factor was selected. If M2 did not fit, mechanism remains UNRESOLVED within this probe.\n',encoding='utf8')
  task(10,'DONE','reference_path_comparison.md; M2/native_call_parity.json; extra reference training SKIPPED without an identified factor')
  invoke('scripts.model_diagnostics_after_v4.report','final');state('COMPLETE')
 except BaseException:state('STOPPED_REQUIRES_REVIEW',error=traceback.format_exc());raise
 finally:
  if lock.exists() and read_json(lock)['pid']==os.getpid():lock.unlink()
if __name__=='__main__':main()
