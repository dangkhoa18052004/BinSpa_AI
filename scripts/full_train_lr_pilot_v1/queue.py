"""Serial local continuation; waits for current control process and free GPU."""
import subprocess,sys
import psutil
from .common import *

def state(phase,**extra):write_json(RD/'queue_state.json',dict(at=now(),phase=phase,pid=os.getpid(),**extra))

def free_gpu():
    start=time.monotonic()
    while True:
        q=command(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader']);assert q['exit_code']==0
        if not q['stdout'].strip():break
        state('WAIT_GPU',processes=q['stdout'],wait_seconds=time.monotonic()-start);time.sleep(5)
    if time.monotonic()-start>5:
        p=RD/'waiting.json';rs=read_json(p) if p.exists() else [];rs.append(dict(end_at=now(),seconds=time.monotonic()-start));write_json(p,rs)

def run(module,*args,gpu=False):
    if gpu:free_gpu()
    state('RUNNING',module=module,args=args)
    log=RD/'logs'/f"{module}_{'_'.join(args) or 'main'}.log";log.parent.mkdir(exist_ok=True)
    with log.open('a',encoding='utf8') as f:
        code=subprocess.call([sys.executable,'-m','scripts.full_train_lr_pilot_v1.'+module,*args],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
    assert code==0,f'{module} {args} failed; inspect {log}'

def main():
    try:
        while True:
            m=read_json(UD/'control/run_manifest.json')
            if m['status']=='COMPLETE':
                while psutil.pid_exists(m['pid']):
                    try:
                        if abs(psutil.Process(m['pid']).create_time()-m['create_time'])>.1:break
                    except psutil.NoSuchProcess:break
                    time.sleep(2)
                break
            assert m['status']=='RUNNING','Control interrupted; inspect saved state before resume'
            state('WAIT_CONTROL',control_pid=m['pid']);time.sleep(5)
        if not (UD/'candidate/run_manifest.json').exists():run('train','candidate',gpu=True)
        else:assert read_json(UD/'candidate/run_manifest.json')['status']=='COMPLETE','Inspect candidate interruption'
        for n in ['control','candidate']:
            if not (RD/'validation'/n/'metrics.json').exists():run('infer',n,gpu=True)
        if not (RD/'decision.json').exists():run('evaluate')
        run('verify');run('report');state('COMPLETE',final_report=str(RD/'FINAL_REPORT.md'))
        print('PILOT QUEUE COMPLETE',flush=True)
    except BaseException as e:
        state('BLOCKED',error=str(e));raise

if __name__=='__main__':main()
