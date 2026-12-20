"""One sequential GPU child at a time. No seed43 scoring before seed44 training."""
import sys
from .common import *

def main():
    assert not (RF/'driver_summary.json').exists()
    t=time.perf_counter();jobs=[]
    pipeline=[('train43','train',['--seed','43']),('train44','train',['--seed','44']),('infer','infer',[]),('evaluate','evaluate',[]),('report','report',[])]
    result=dict(at=now(),status='RUNNING',pid=__import__('os').getpid(),jobs=jobs)
    write_json(RF/'driver_summary.json',result)
    for name,module,args in pipeline:
        cmd=[sys.executable,'-u','-m',f'scripts.{VERSION}.{module}',*args]
        print('START_JOB',name,now(),flush=True);jt=time.perf_counter()
        with (UF/f'{name}_console.log').open('w',encoding='utf8') as log:
            p=subprocess.run(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        jobs.append(dict(name=name,seconds=time.perf_counter()-jt,exit_code=p.returncode))
        print('END_JOB',name,p.returncode,now(),flush=True)
        if p.returncode:
            result.update(status='STOPPED_TECHNICAL_OR_RESOURCE',seconds=time.perf_counter()-t)
            write_json(RF/'driver_summary.json',result);return
        write_json(RF/'driver_summary.json',result)
    result.update(status='COMPLETE',seconds=time.perf_counter()-t,finished_at=now())
    write_json(RF/'driver_summary.json',result)

if __name__=='__main__':main()
