"""A newly requested pre-main resource recheck; preserves the original stop evidence.

Scientific inputs and all numerical operations remain those of the frozen Engine.
Only the pre-augmentation RAM cache capacity is increased from2GiB to8GiB.
"""
import gc
import subprocess
import traceback
import psutil
import numpy as np
import torch
from .common import *
from .engine import Engine

OUT=RF/'recheck_01'
RUN=UF/'recheck_01'

def main():
    assert not OUT.exists(), 'recheck already exists; never overwrite previous evidence'
    OUT.mkdir();RUN.mkdir()
    t=time.perf_counter();ct=time.process_time()
    old=read_json(RF/'dryrun.json');assert old['status']=='RESOURCE_NOT_READY'
    report=dict(at=now(),status='RUNNING',main_started=False,reason='user repeated request; available RAM/GPU memory changed',
        original_stop_sha256=sha(RF/'dryrun.json'),original_protocol_sha256=sha(RF/'protocol_lock.json'),
        scientific_config_sha256=sha(CF/'effective_config.json'),cache_GiB=8.,recipe_changed=False,
        budget_gpu_seconds=21600,previous_gpu_seconds=sum(x['seconds'] for x in read_json(RF/'gpu_sessions.json')),
        environment=dict(RAM=psutil.virtual_memory()._asdict(),GPU=subprocess.check_output(['nvidia-smi'],text=True)))
    write_json(OUT/'resource_check.json',report)
    rows=[]
    try:
        e=Engine()
        assert sha(INIT)==INIT_SHA
        e.inputs.cache.limit=8*2**30
        views=sorted({x['view_id'] for x in e.order},key=lambda v:(e.inputs.pool[v]['parent_image_id'],v))
        wt=time.perf_counter()
        for j,v in enumerate(views):
            if psutil.virtual_memory().available<.75*2**30:
                report.update(status='RESOURCE_NOT_READY',reason='insufficient RAM to keep complete pool resident with0.75GiB reserve',cached_views=j)
                break
            e.inputs.cache.get(v)
            if (j+1)%200==0:print('CACHE',j+1,'RAM_available_GiB',round(psutil.virtual_memory().available/2**30,2),flush=True)
        if report['status']=='RUNNING':
            e.inputs.cache._src=(None,None);gc.collect()
            report.update(cache_warm_seconds=time.perf_counter()-wt,cache_bytes=e.inputs.cache.bytes,cached_views=len(e.inputs.cache.data),pool_views=len(e.pool))
            assert len(e.inputs.cache.data)==len(e.pool)
            for i in range(50):
                r=e.window();rows.append(r)
                with (RUN/'dryrun_steps.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(r,allow_nan=False)+'\n')
                print('RECHECK',i+1,'sec',round(r['seconds'],3),'loss',round(r['loss'],3),'skip',r['skipped'],flush=True)
                storage()
                if i>=11:
                    med=float(np.median([x['seconds'] for x in rows[5:]]))
                    estimate=med*5700*1.15+1800+(time.perf_counter()-t)+report['previous_gpu_seconds']
                    report.update(median_window_seconds=med,projected_train_seconds=med*5700,projected_total_gpu_seconds=estimate,
                        method='median after5 warm-cache windows *5700 *1.15 +1800 QA/inference reserve +all technical GPU session wall time')
                    if estimate>21600:
                        report.update(status='RESOURCE_NOT_READY',reason='measured warm-cache whole-round projection still exceeds6h')
                        break
            if report['status']=='RUNNING':
                report['status']='RESOURCE_MEASUREMENT_PASS'
                e.save(RUN/'dry_state.pt')
            report.update(successful_updates=e.successful,AMP_skips=e.skips,EMA_updates=e.ema.updates,
                peak_reserved_bytes=torch.cuda.max_memory_reserved(),RAM_after=psutil.virtual_memory()._asdict())
    except BaseException as exc:
        report.update(status='TECHNICAL_NOT_READY',error=repr(exc),traceback=traceback.format_exc())
        raise
    finally:
        report.update(completed_windows=len(rows),elapsed_seconds=time.perf_counter()-t,CPU_process_seconds=time.process_time()-ct,disk=storage())
        write_json(OUT/'resource_check.json',report)
        print('RESULT',report['status'],report.get('median_window_seconds'),report.get('projected_total_gpu_seconds'),flush=True)

if __name__=='__main__':main()
