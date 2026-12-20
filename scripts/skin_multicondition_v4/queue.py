"""Single-process durable queue: paired pilots, full runs, conditional confirmation and handoff."""
import os
import subprocess
import sys
import traceback
import psutil
import numpy as np
from .common import *

def state(status,**extra):
    write_json(REPORT/'queue_state.json',dict(at=now(),pid=os.getpid(),create_time=psutil.Process().create_time(),status=status,**extra))

def wait_gpu():
    while True:
        q=command(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader'])
        if q['exit_code']==0 and not q['stdout'].strip():return
        state('WAITING_GPU',reason='Existing GPU process; not stopped by V4',processes=q)
        time.sleep(30)

def invoke(module,*args,gpu=False):
    if gpu:wait_gpu()
    tag=module.split('.')[-1]+'_'+'_'.join(str(a).replace('--','') for a in args)
    log=REPORT/'logs'/f'{tag}.log';log.parent.mkdir(parents=True,exist_ok=True)
    state('RUNNING',command=[module,*args],log=str(log))
    with log.open('a',encoding='utf8') as f:
        p=subprocess.Popen([sys.executable,'-u','-m',module,*map(str,args)],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        state('RUNNING',command=[module,*args],child_pid=p.pid,child_create_time=psutil.Process(p.pid).create_time(),log=str(log))
        rc=p.wait()
    if rc:raise RuntimeError(f'Subprocess failed {rc}: {module} {args}; {log}')

def train(arm,seed,mode):
    path=RUNS/f'{arm}_s{seed}_{mode}'/'run_manifest.json';args=['--arm',arm,'--seed',str(seed),'--mode',mode]
    if path.exists():
        m=read_json(path)
        if m['status']=='COMPLETE':return
        # Never run two jobs or automatically retry a genuine recipe failure.
        if psutil.pid_exists(m.get('pid',-1)):
            try:
                if abs(psutil.Process(m['pid']).create_time()-m['create_time'])<.01:raise RuntimeError('Existing run process is still alive')
            except psutil.NoSuchProcess:pass
        if m['status']=='FAILED':raise RuntimeError('Technical/recipe failure needs inspection: '+str(path))
        assert (path.parent/'weights/last.pt').exists(),'No checkpoint to resume'
        args+=['--resume']
    invoke('scripts.skin_multicondition_v4.train',*args,gpu=True)

def pilot_report():
    def code_hashes():
        return {str(Path(__file__).with_name(f)):sha(Path(__file__).with_name(f)) for f in ['train.py','engine.py','data.py','kd.py','common.py','search.py','cache.py','objective.py','gates.py']}
    assert read_json(REPORT/'integration_checks.json')['resume_after_pilot']['status']=='PASS'
    allrows=[];manifests={};epochseconds={}
    for arm in ['R0','R1']:
        p=RUNS/f'{arm}_s42_pilot';m=read_json(p/'run_manifest.json');assert m['status']=='COMPLETE' and m['epochs']==2 and m['optimizer_steps']==95
        assert m['code_hashes']==code_hashes(),'Pilot code has changed'
        manifests[arm]=m;history=read_json(p/'epoch_history.json');epochseconds[arm]=float(np.mean([r['training_seconds'] for r in history]));allrows+=read_jsonl(p/'loss_trace.jsonl') if arm=='R1' else []
    assert manifests['R0']['microbatch']==manifests['R1']['microbatch']
    ratios=[r['gradient_ratio'] for r in allrows if 'gradient_ratio' in r and r['lambda_value']>0]
    gradients=[r['KD_gradient_norm'] for r in allrows if 'KD_gradient_norm' in r]
    assert ratios and any(x>0 for x in gradients),'BLOCKED_RECIPE: no useful KD gradient in pilot'
    assert sum(x>1 for x in ratios)<=len(ratios)/2,'BLOCKED_RECIPE: KD dominates GT gradient in majority of measured batches'
    assert all(np.isfinite(x) for r in allrows for x in [r['GT_loss'],r['KD_loss'],r['total_loss']])
    assert manifests['R1']['initial_teacher_state_hash']==manifests['R1']['teacher_state_hash']
    # Conservative inference/analysis allowance:10 milestones x90s per arm plus25% training margin.
    expected=30*sum(epochseconds.values())*1.25+20*90+600
    result=dict(at=now(),status='PASS',microbatch=manifests['R0']['microbatch'],effective_batch=8,epochs_per_arm=2,optimizer_steps_per_arm=95,mean_epoch_seconds=epochseconds,KD_gradient_ratio=dict(n=len(ratios),mean=float(np.mean(ratios)),max=max(ratios),dominating_batches=sum(x>1 for x in ratios)),teacher_immutable=True,peak_reserved_GiB={a:m['peak_reserved_GiB'] for a,m in manifests.items()},paired_seed42_estimated_seconds=expected,remaining_GPU_seconds=43200-budget_used(),training_code_hashes=code_hashes(),technical_only_no_validation=True,storage=storage())
    if expected>43200-budget_used():result['status']='INCOMPLETE_BUDGET'
    write_json(REPORT/'pilot.json',result)
    task(8,'DONE' if result['status']=='PASS' else 'BLOCKED','pilot.json; two paired pilots; actual gradient/resources; no quality tuning')
    assert result['status']=='PASS','INCOMPLETE_BUDGET: paired seed42 projection exceeds remaining allowance'
    return result

def main():
    lock=REPORT/'queue.lock';lock.parent.mkdir(parents=True,exist_ok=True)
    if lock.exists():
        old=read_json(lock)
        if psutil.pid_exists(old['pid']) and abs(psutil.Process(old['pid']).create_time()-old['create_time'])<.01:raise RuntimeError('V4 queue already alive')
        lock.rename(lock.with_name('queue_stale_'+str(int(time.time()))+'.json'))
    write_json(lock,dict(pid=os.getpid(),create_time=psutil.Process().create_time(),at=now()))
    try:
        protected_check()
        for p,h in read_json(REPORT/'input_manifest.json')['hashes'].items():assert sha(p)==h
        assert read_json(REPORT/'integration_checks.json')['status']=='PASS'
        assert read_json(REPORT/'search_equivalence.json')['status']=='PASS'
        for arm in ['R0','R1']:train(arm,42,'pilot')
        pilot_report()
        for arm in ['R0','R1']:train(arm,42,'full')
        invoke('scripts.skin_multicondition_v4.evaluate','compare42')
        if read_json(REPORT/'seed42_decision.json')['confirmation_enabled']:
            for seed in [43,44]:
                for arm in ['R0','R1']:train(arm,seed,'full')
        invoke('scripts.skin_multicondition_v4.evaluate','select')
        if read_json(REPORT/'selection.json')['candidate_arm']:invoke('scripts.skin_multicondition_v4.runtime',gpu=True)
        invoke('scripts.skin_multicondition_v4.finalize')
        state('COMPLETE',quality_outcome=read_json(REPORT/'selection.json')['quality_outcome'])
    except BaseException:
        state('STOPPED_REQUIRES_REVIEW',error=traceback.format_exc())
        (REPORT/'RUNNING.md').write_text('# V4 đã dừng\n\nChưa hoàn tất. Xem queue_state.json và log để xác định nguyên nhân; giữ B0. Không tự bỏ kiểm tra hoặc đổi recipe.\n',encoding='utf8')
        raise
    finally:
        if lock.exists() and read_json(lock)['pid']==os.getpid():lock.unlink()

if __name__=='__main__':main()
