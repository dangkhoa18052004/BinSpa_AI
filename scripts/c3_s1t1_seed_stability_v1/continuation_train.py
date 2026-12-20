"""Exactly one clean run per new seed. Separate logs retain rollback/replay evidence."""
import argparse
import os
import psutil
import torch
import numpy as np
from .continuation_common import *
from .engine import Engine,cpu
from .preflight import warm,finite_state

def verify_lock():
    lock=read_json(RF/'execution_lock.json');assert lock['status']=='LOCKED'
    for p,h in lock['hashes'].items():assert sha(ROOT/p)==h,p
    protected_check()
    return lock

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--seed',type=int,choices=[43,44],required=True);ap.add_argument('--resume',action='store_true');args=ap.parse_args()
    verify_lock();assert read_json(RF/'training_checks.json')['status']=='PASS'
    out=RF/f'seed{args.seed}';run=UF/f'seed{args.seed}/train';out.mkdir(exist_ok=True);run.mkdir(parents=True,exist_ok=True)
    path=out/'training_summary.json';prior=read_json(path) if path.exists() else None
    if args.resume:
        assert prior and prior['status'] in ['INTERRUPTED','RUNNING'] and (run/'last.pt').exists()
        try:alive=psutil.pid_exists(prior['pid']) and abs(psutil.Process(prior['pid']).create_time()-prior['process_created'])<.1
        except psutil.NoSuchProcess:alive=False
        assert not alive
    else:assert prior is None,'no second clean initialization/main allowed'
    if args.seed==44:assert read_json(RF/'seed43/training_summary.json')['status']=='COMPLETE'
    assert not (UF/'gpu_owner.json').exists()
    assert not (ROOT/'runs/skin_multicondition_v1/gpu.lock').exists()
    assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader'],text=True).strip()
    owner=dict(pid=os.getpid(),process_created=psutil.Process().create_time(),seed=args.seed,at=now())
    with (UF/'gpu_owner.json').open('x',encoding='utf8') as f:json.dump(owner,f)
    t=time.perf_counter();ct=time.process_time();remaining=43200-used_gpu()-1800
    session=0 if not prior else len(prior['sessions']);steps=run/f'steps_session{session:02d}.jsonl'
    summary=dict(at=now(),status='INITIALIZING',main_started=False,seed=args.seed,pid=os.getpid(),process_created=owner['process_created'],
        planned_epochs=60,clean_main_runs=1,sessions=[] if not prior else prior['sessions'],execution_lock_sha256=sha(RF/'execution_lock.json'))
    summary['sessions'].append(dict(at=now(),session=session,resume=args.resume,log=steps.relative_to(ROOT).as_posix()))
    write_json(path,summary);last_save=0
    try:
        e=Engine(args.seed,pretrained=not args.resume)
        if args.resume:
            e.restore(run/'last.pt');assert e.position%8==0 and e.calls>=50,'early boundary before50 not certified'
            summary['sessions'][-1]['resumed_at_position']=e.position
        else:
            assert e.position==e.calls==e.successful==e.skips==e.ema.updates==0 and len(e.optimizer.state)==0
            write_json(out/'initialization_report.json',dict(at=now(),seed=args.seed,clean_COCO_init=True,init_sha256=sha(INIT),load_report=e.adapter.load_report,
                no_dryrun_or_project_weights=True,fresh_AdamW_scaler_EMA_scheduler=True))
        cache=warm(e);summary.update(status='RUNNING',main_started=True,cache=cache)
        write_json(path,summary)
        epochs=[]
        while e.position<45600:
            assert time.perf_counter()-t<remaining,'INCOMPLETE_RESOURCE: total GPU wall budget reserve'
            r=e.window();epochs.append(r)
            with steps.open('a',encoding='utf8') as f:f.write(json.dumps(r,allow_nan=False)+'\n')
            if e.calls>=50 and (e.calls%25==0 or e.position%760==0):
                e.save(run/'last.pt');last_save=e.position;storage()
            if e.calls%10==0:
                summary.update(calls=e.calls,position=e.position,completed_epochs=e.position//760,successful_updates=e.successful,AMP_skips=e.skips,
                    EMA_updates=e.ema.updates,last_loss=r['loss'],last_window_seconds=r['seconds'],session_seconds=time.perf_counter()-t,
                    peak_reserved_bytes=torch.cuda.max_memory_reserved(),last_atomic_position=last_save)
                write_json(path,summary)
                print('TRAIN',args.seed,'calls',e.calls,'epoch',round(e.position/760,3),'loss',round(r['loss'],4),'seconds',round(r['seconds'],3),'skips',e.skips,flush=True)
            if e.position%760==0:
                row=dict(epoch=e.position//760,position=e.position,calls=e.calls,successful=e.successful,AMP_skips=e.skips,EMA_updates=e.ema.updates,
                    mean_loss=float(np.mean([v['loss'] for v in epochs])),mean_window_seconds=float(np.mean([v['seconds'] for v in epochs])),
                    elapsed_seconds=time.perf_counter()-t,lr=r['lr'],peak_reserved_bytes=torch.cuda.max_memory_reserved(),session=session)
                with (run/'epochs.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
                epochs=[];print('EPOCH',args.seed,row['epoch'],'COMPLETE',flush=True)
        assert e.calls==5700 and e.position==45600 and e.ema.updates==5700 and e.successful+e.skips==5700
        finite_state(e.model.state_dict());finite_state(e.ema.module.state_dict());finite_state(e.optimizer.state_dict())
        final=dict(kind=VERSION,model=cpu(e.ema.module.state_dict()),weights_kind='EMA',epoch=60,seed=args.seed,num_classes=8,canonical_classes=LABELS,
            protocol_lock_sha256=sha(RF/'protocol_lock.json'),optimizer_calls=e.calls,successful_updates=e.successful,AMP_skips=e.skips,EMA_updates=e.ema.updates)
        torch.save(final,run/'final_EMA.tmp');(run/'final_EMA.tmp').replace(run/'final_EMA.pt')
        ck=torch.load(run/'final_EMA.pt',map_location='cpu',weights_only=False)
        assert all(torch.equal(v.cpu(),ck['model'][k]) for k,v in e.ema.module.state_dict().items())
        summary.update(status='COMPLETE',completed_epochs=60,position=e.position,calls=e.calls,successful_updates=e.successful,AMP_skips=e.skips,
            EMA_updates=e.ema.updates,candidate_checkpoint=(run/'final_EMA.pt').relative_to(ROOT).as_posix(),candidate_sha256=sha(run/'final_EMA.pt'),
            checkpoint_reload='EXACT_STATE',finite_live_EMA_AdamW=True,quality_metrics_used=False)
    except BaseException as ex:
        import traceback
        summary.update(status='INCOMPLETE_RESOURCE' if 'RESOURCE' in str(ex) else 'INTERRUPTED',error=repr(ex),traceback=traceback.format_exc(),last_atomic_position=last_save)
        raise
    finally:
        elapsed=time.perf_counter()-t
        summary['sessions'][-1].update(seconds=elapsed,CPU_process_seconds=time.process_time()-ct,status=summary['status'])
        summary.update(total_main_seconds=sum(x.get('seconds',0) for x in summary['sessions']),finished_at=now(),disk=storage())
        write_json(path,summary)
        sessions=read_json(RF/'gpu_sessions.json');sessions.append(dict(name=f'train_seed{args.seed}_session{session}',seconds=elapsed,CPU_process_seconds=time.process_time()-ct,status=summary['status']))
        write_json(RF/'gpu_sessions.json',sessions)
        (UF/'gpu_owner.json').rename(UF/f'gpu_owner_completed_seed{args.seed}_session{session}_{os.getpid()}.json')
        print('TRAIN_RESULT',args.seed,summary['status'],flush=True)

if __name__=='__main__':main()
