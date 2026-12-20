"""One clean COCO-init seed2026 main run; full state resume only, EMA60 only."""
import argparse
import os
import gc
import psutil
import numpy as np
import torch
from .common import *
from .engine import Engine,cpu

OUT=RF/'continuation_01'
RUN=UF/'continuation_01'

def used_before_main():
    return (sum(x['seconds'] for x in read_json(RF/'gpu_sessions.json'))+
            read_json(RF/'recheck_01/resource_check.json')['elapsed_seconds']+
            read_json(OUT/'training_checks.json')['seconds']+
            read_json(OUT/'resume_diagnostic.json')['seconds']+
            read_json(OUT/'training_checks_verified.json')['seconds'])

def verify_lock():
    lock=read_json(OUT/'protocol_lock.json');assert lock['execution_ready'] and lock['status']=='LOCKED'
    for p,h in lock['hashes'].items():assert sha(ROOT/p)==h,p
    protected_check()
    return lock

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--resume',action='store_true');args=ap.parse_args()
    lock=verify_lock();assert read_json(OUT/'training_checks_verified.json')['status']=='PASS'
    path=OUT/'training_summary.json'
    prior=read_json(path) if path.exists() else None
    if args.resume:
        assert prior and prior['status'] in ('INTERRUPTED','RUNNING','INCOMPLETE_RESOURCE')
        assert (RUN/'train/last.pt').exists()
        try:alive=psutil.pid_exists(prior['pid']) and abs(psutil.Process(prior['pid']).create_time()-prior['process_created'])<.1
        except psutil.NoSuchProcess:alive=False
        assert not alive,'original main still alive'
    else:assert not prior,'only one main run; use same-run resume when warranted'
    for p in [ROOT/'runs/skin_multicondition_v1/gpu.lock']:
        assert not p.exists(),f'other GPU lock exists: {p}'
    t=time.perf_counter();ct=time.process_time();old_seconds=prior.get('total_main_seconds',0) if prior else 0
    remaining=21600-used_before_main()-old_seconds
    summary=dict(at=now(),status='INITIALIZING',main_started=False,main_runs=1,seed=2026,planned_epochs=60,
        pid=os.getpid(),process_created=psutil.Process().create_time(),previous_main_seconds=old_seconds,
        protocol_lock_sha256=sha(OUT/'protocol_lock.json'),history=[] if not prior else prior.get('history',[]))
    summary['history'].append(dict(at=now(),resume=args.resume,pid=os.getpid()))
    write_json(path,summary)
    last_save=-1;rows=[];epoch_rows=[]
    try:
        e=Engine(pretrained=not args.resume)
        if args.resume:
            e.restore(RUN/'train/last.pt')
            assert e.position%8==0
            summary['resume_at_position']=e.position
        else:
            assert e.position==e.calls==e.successful==e.skips==e.ema.updates==0 and not len(e.optimizer.state)
            write_json(OUT/'initialization_report.json',dict(at=now(),from_Coco=True,dryrun_weights_used=False,init_sha256=sha(INIT),
                load_report=e.adapter.load_report,head_shape=list(e.model.class_embed.weight.shape),fresh_state=True,
                model_config=e.adapter.mc.model_dump(mode='json'),train_config=e.adapter.tc.model_dump(mode='json')))
        # Cache capacity changes only I/O. Scientific order/augmentation remain immutable.
        e.inputs.cache.limit=8*2**30
        for v in sorted({o['view_id'] for o in e.order},key=lambda v:(e.inputs.pool[v]['parent_image_id'],v)):
            assert psutil.virtual_memory().available>.75*2**30,'INCOMPLETE_RESOURCE: RAM cache residency'
            e.inputs.cache.get(v)
        e.inputs.cache._src=(None,None);gc.collect()
        assert len(e.inputs.cache.data)==len(e.pool)
        summary.update(status='RUNNING',main_started=True,calls=e.calls,position=e.position,cache_bytes=e.inputs.cache.bytes)
        write_json(path,summary)
        (RUN/'train').mkdir(exist_ok=True)
        while e.position<45600:
            # Reserve30min for the complete evaluation/latency phase. Do not score a partial run.
            assert time.perf_counter()-t<remaining-1800,'INCOMPLETE_RESOURCE: main wall budget exhausted'
            r=e.window();rows.append(r)
            with (RUN/'train/steps.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(r,allow_nan=False)+'\n')
            if e.calls%25==0 or e.position%760==0:
                e.save(RUN/'train/last.pt');last_save=e.position;storage()
            if e.calls%10==0:
                summary.update(calls=e.calls,position=e.position,successful_updates=e.successful,AMP_skips=e.skips,EMA_updates=e.ema.updates,
                    total_main_seconds=old_seconds+time.perf_counter()-t,completed_epochs=e.position//760,last_loss=r['loss'],last_window_seconds=r['seconds'],
                    peak_reserved_bytes=torch.cuda.max_memory_reserved())
                write_json(path,summary)
                print('MAIN',e.calls,'epoch',round(e.position/760,3),'loss',round(r['loss'],4),'s',round(r['seconds'],3),'skips',e.skips,flush=True)
            if e.position%760==0:
                er=dict(epoch=e.position//760,inputs=e.position,calls=e.calls,successful_updates=e.successful,AMP_skips=e.skips,EMA_updates=e.ema.updates,
                    mean_loss=float(np.mean([x['loss'] for x in rows])),mean_window_seconds=float(np.mean([x['seconds'] for x in rows])),
                    elapsed_seconds=time.perf_counter()-t,lr=r['lr'],peak_reserved_bytes=torch.cuda.max_memory_reserved())
                with (RUN/'train/epochs.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(er,allow_nan=False)+'\n')
                print('EPOCH',er['epoch'],'COMPLETE','loss',round(er['mean_loss'],4),flush=True)
                rows=[]
        assert e.calls==5700 and e.position==45600 and e.ema.updates==5700
        final=dict(kind=VERSION,model=cpu(e.ema.module.state_dict()),weights_kind='EMA',epoch=60,seed=2026,
            num_classes=8,canonical_classes=LABELS,protocol_lock_sha256=sha(OUT/'protocol_lock.json'),
            optimizer_calls=e.calls,successful_updates=e.successful,AMP_skips=e.skips,EMA_updates=e.ema.updates)
        tmp=RUN/'train/final_EMA.tmp';torch.save(final,tmp);tmp.replace(RUN/'train/final_EMA.pt')
        # Independent plain state-dict reload into the current EMA module, exact tensors.
        ck=torch.load(RUN/'train/final_EMA.pt',map_location='cpu',weights_only=False)
        assert all(torch.equal(v.cpu(),ck['model'][k]) for k,v in e.ema.module.state_dict().items())
        summary.update(status='COMPLETE',completed_epochs=60,position=e.position,calls=e.calls,successful_updates=e.successful,AMP_skips=e.skips,
            EMA_updates=e.ema.updates,candidate_checkpoint=str((RUN/'train/final_EMA.pt').relative_to(ROOT)),
            candidate_sha256=sha(RUN/'train/final_EMA.pt'),checkpoint_reload='EXACT_STATE',quality_metrics_used=False)
    except BaseException as ex:
        import traceback
        summary.update(status='INCOMPLETE_RESOURCE' if 'RESOURCE' in str(ex) else 'INTERRUPTED',error=repr(ex),traceback=traceback.format_exc())
        if 'e' in locals():summary.update(position=e.position,calls=e.calls,successful_updates=e.successful,AMP_skips=e.skips,last_atomic_checkpoint_position=last_save)
        raise
    finally:
        summary.update(total_main_seconds=old_seconds+time.perf_counter()-t,session_CPU_process_seconds=time.process_time()-ct,finished_at=now(),disk=storage())
        write_json(path,summary)
        print('MAIN_STATUS',summary['status'],summary.get('completed_epochs'),flush=True)

if __name__=='__main__':main()
