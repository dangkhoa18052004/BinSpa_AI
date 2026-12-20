"""Continue after seed44 was blocked BEFORE initialization by GPU-busy guard.

Original code/config/execution lock stay unchanged. Wait for observed GPU idle
between subprocesses; never kill another process, overwrite history or retrain43.
"""
import os
import sys
from .continuation_common import *

def idle():
    start=time.perf_counter()
    while True:
        output=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader'],text=True).strip()
        if not output:return
        print('WAIT_GPU_IDLE',output,flush=True)
        assert time.perf_counter()-start<120,'GPU not idle; keep other user jobs untouched'
        time.sleep(5)

def main():
    path=RF/'recovery_driver_01.json';assert not path.exists()
    assert read_json(RF/'seed43/training_summary.json')['status']=='COMPLETE'
    assert not (RF/'seed44/training_summary.json').exists(),'seed44 already initialized; this driver cannot restart it'
    assert not (UF/'gpu_owner.json').exists()
    lock=read_json(RF/'execution_lock.json')
    for p,h in lock['hashes'].items():assert sha(ROOT/p)==h,p
    previous=read_json(RF/'driver_summary.json')
    assert previous['status']=='STOPPED_TECHNICAL_OR_RESOURCE' and previous['jobs'][-1]['name']=='train44'
    summary=dict(at=now(),status='RUNNING',pid=os.getpid(),reason='seed44 blocked byGPU-busy guard before main init; currently idle',
        original_driver_sha256=sha(RF/'driver_summary.json'),seed43_retrained=False,seed44_previous_main_started=False,
        budget_remaining_GPU_seconds=43200-used_gpu(),jobs=[])
    write_json(path,summary);t=time.perf_counter()
    pipeline=[('train44','continuation_train',['--seed','44']),('infer','continuation_infer',[]),
              ('evaluate','continuation_evaluate',[]),('report','continuation_report',[])]
    try:
        for name,module,args in pipeline:
            if name in ['train44','infer']:idle()
            print('RECOVERY_START',name,now(),flush=True);st=time.perf_counter()
            with (UF/f'{name}_recovery01_console.log').open('x',encoding='utf8') as log:
                p=subprocess.run([sys.executable,'-u','-m',f'scripts.{VERSION}.{module}',*args],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
            summary['jobs'].append(dict(name=name,seconds=time.perf_counter()-st,exit_code=p.returncode))
            print('RECOVERY_END',name,p.returncode,now(),flush=True)
            if p.returncode:
                summary.update(status='STOPPED_TECHNICAL_OR_RESOURCE',seconds=time.perf_counter()-t)
                write_json(path,summary);return
            write_json(path,summary)
        summary.update(status='COMPLETE',seconds=time.perf_counter()-t,finished_at=now());write_json(path,summary)
    except BaseException as ex:
        summary.update(status='STOPPED',error=repr(ex),seconds=time.perf_counter()-t);write_json(path,summary);raise

if __name__=='__main__':main()
