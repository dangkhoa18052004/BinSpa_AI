"""Fixed paired training, durable checkpointing, and gated milestone selection."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse
import gc
import shutil
import traceback
import numpy as np
import torch
import psutil
from .common import *
from .data import dataset,batch_for
from .engine import Engine,pure_model
from .cache import Cache
from .search import search
from .gates import gate
from scripts.skin_multicondition_v1.recall_recovery import capped
from scripts.skin_multicondition_v1.evaluation.evaluator import coco_metrics,validate_predictions
from scripts.skin_multicondition_v2.inference import Predictor

def code_hashes():
    return {str(Path(__file__).with_name(f)):sha(Path(__file__).with_name(f)) for f in ['train.py','engine.py','data.py','kd.py','common.py','search.py','cache.py','objective.py','gates.py']}

def milestone(e,run,deadline):
    out=run/f'val_epoch_{e.epoch:02}';out.mkdir(exist_ok=True);temp=out/'student.pt'
    torch.save(dict(model=pure_model(e.ema.ema).half(),ema=None,train_args=vars(e.model.args),epoch=e.epoch-1,version=__import__('ultralytics').__version__),temp)
    predictor=Predictor(temp,read_json(CONFIG/'protocol.json')['validation_profile']);coco=read_json(DATA/'coco/val.json');records=[];traces=[];start=time.monotonic()
    for im in coco['images']:
        assert time.monotonic()<deadline-30,'INCOMPLETE_BUDGET: inference deadline'
        r,t=predictor.predict(im);records.append(r);traces.append(dict(image_id=im['id'],**t))
    del predictor;gc.collect();torch.cuda.empty_cache()
    jsonl(out/'predictions.jsonl',records);write_json(out/'inference_trace.json',traces)
    ap=coco_metrics(coco,validate_predictions(coco,records,500),500)
    b=read_json(REPORT/'baseline.json');bc=Cache(coco,capped(read_jsonl(b['predictions']),500));result=search(coco,records,bc,out/'threshold_search')
    result.update(epoch=e.epoch,AP500=ap['AP50_95'],AP50=ap['AP50'],gate=gate(result['fit_metrics'],b['metrics'],ap['AP50_95'],b['AP500']),inference_and_analysis_seconds=time.monotonic()-start,predictions_sha256=sha(out/'predictions.jsonl'),model_state_view='EMA')
    write_json(out/'evaluation.json',result)
    selection_path=run/'checkpoint_selection.json';selection=read_json(selection_path) if selection_path.exists() else {}
    def rank(r,kind):
        if kind=='best_eligible':return (r['J'],r['fit_metrics']['macro_recall'],-r['fit_metrics']['FP_per_image'],-r['epoch'])
        return (-r['normalized_violation'],r['J'],-r['epoch'])
    for kind in ['best_diagnostic','best_eligible']:
        if kind=='best_eligible' and not result['gate']['passes']:continue
        if kind not in selection or rank(result,kind)>rank(selection[kind],kind):
            dest=run/'weights'/f'{kind}.pt';shutil.copyfile(temp,dest)
            selection[kind]=dict(result,checkpoint=str(dest),checkpoint_sha256=sha(dest),predictions=str(out/'predictions.jsonl'))
    write_json(selection_path,selection);temp.unlink()
    print(now(),run.name,'VAL',e.epoch,'J',result['J'],'gate',result['gate']['passes'],result['gate']['failed'],flush=True)

def run(arm,seed,mode,resume=False,micro=None):
    torch.set_num_threads(4);torch.backends.cudnn.benchmark=False;torch.use_deterministic_algorithms(True,warn_only=True)
    cfg=read_json(CONFIG/'protocol.json');assert sha(CONFIG/'protocol.json')==read_json(REPORT/'protocol_lock.json')['sha256']
    assert sha(WEIGHTS)==cfg['weights_sha256'];assert sha(REPORT/'sample_manifest.jsonl')==cfg['sample_manifest_sha256'];assert sha(REPORT/'virtual_pool.jsonl')==cfg['pool_sha256']
    if mode=='full':
        pilot=read_json(REPORT/'pilot.json');assert pilot['status']=='PASS'
        assert pilot['training_code_hashes']==code_hashes(),'Code changed after pilot freeze'
        micro=pilot['microbatch']
    else:micro=micro or read_json(REPORT/'integration_checks.json')['microbatch_tested']
    if seed!=42:assert read_json(REPORT/'seed42_decision.json')['confirmation_enabled']
    rid=f'{arm}_s{seed}_{mode}';folder=RUNS/rid;mp=folder/'run_manifest.json'
    if not resume:
        assert not folder.exists(),'Never overwrite an existing V4 run'
        folder.mkdir(parents=True);m=dict(at=now(),arm=arm,seed=seed,mode=mode,status='INITIALIZED',microbatch=micro,protocol_sha256=sha(CONFIG/'protocol.json'),code_hashes=code_hashes(),resume_history=[])
    else:
        m=read_json(mp);assert m['status']!='COMPLETE';assert m['code_hashes']==code_hashes()
        m['resume_history'].append(dict(at=now(),last_sha256=sha(folder/'weights/last.pt')))
    m.update(status='RUNNING',pid=os.getpid(),create_time=psutil.Process().create_time());write_json(mp,m)
    target=2 if mode=='pilot' else 30
    schedule=[r for r in read_jsonl(REPORT/'sample_manifest.jsonl') if r['seed']==seed];ds=dataset(True)
    epochs=folder/'epoch_history.json';history=read_json(epochs) if epochs.exists() else []
    taskid=8 if mode=='pilot' else 9 if arm=='R0' else 10
    if seed==42:task(taskid,'IN_PROGRESS',str(mp))
    try:
        with gpu_session(rid) as deadline:
            start=time.monotonic();torch.cuda.reset_peak_memory_stats();e=Engine(arm,seed)
            if resume:e.restore(folder/'weights/last.pt')
            m['initial_teacher_state_hash']=e.teacher.initial_hash if e.teacher else None;write_json(mp,m)
            if resume and mode=='full' and e.position==0 and e.epoch and e.epoch%3==0 and not (folder/f'val_epoch_{e.epoch:02}'/'evaluation.json').exists():
                milestone(e,folder,deadline)
            while e.epoch<target:
                epoch=e.epoch;epoch_start=time.monotonic();losses=[];counts={k:0 for k in PROTECTED};measurements=[]
                for pos in range(e.position,380,micro):
                    if time.monotonic()>deadline-90:
                        e.save(folder/'weights/last.pt');raise TimeoutError('INCOMPLETE_BUDGET: safe batch checkpoint saved')
                    batch=batch_for(ds,schedule[epoch*380+pos:epoch*380+pos+micro],'cuda')
                    row=e.step_batch(batch,measure=(pos%(micro*25)==0));row.update(epoch=epoch+1,batch_start=pos,at=now())
                    losses.append([row['GT_loss'],row['KD_loss']])
                    for k in PROTECTED:counts[k]+=row['KD_counts'][k]
                    if 'gradient_ratio' in row:measurements.append(row)
                    with (folder/'loss_trace.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(row)+'\n')
                    if pos%(micro*25)==0:
                        write_json(folder/'progress.json',dict(at=now(),epoch=epoch+1,completed_epochs=e.epoch,position=e.position,samples_per_epoch=380,target_epochs=target,optimizer_steps=e.steps,pending_images=e.pending,session_seconds=time.monotonic()-start,loss=row,status='RUNNING'))
                e.end_epoch();teacher_hash=e.teacher.verify() if e.teacher else None
                training_seconds=time.monotonic()-epoch_start
                stat=dict(epoch=e.epoch,optimizer_steps=e.steps,pending_images=e.pending,training_seconds=training_seconds,mean_GT_loss=float(np.mean(losses,0)[0]),mean_KD_loss=float(np.mean(losses,0)[1]),KD_counts=counts,gradient_measurements=measurements,native_criterion_updates=e.criterion.updates,native_o2m=e.criterion.o2m,teacher_state_hash=teacher_hash,peak_reserved_GiB=torch.cuda.max_memory_reserved()/2**30)
                history.append(stat);write_json(epochs,history)
                # Persist full train state before validation so an interrupted milestone can be repeated safely.
                e.save(folder/'weights/last.pt',dict(milestone_pending=mode=='full' and e.epoch%3==0))
                if mode=='full' and e.epoch%3==0:milestone(e,folder,deadline)
                if mode=='full' and e.epoch%3==0:e.save(folder/'weights/last.pt',dict(milestone_pending=False))
                write_json(folder/'progress.json',dict(at=now(),epoch=e.epoch,completed_epochs=e.epoch,position=0,target_epochs=target,optimizer_steps=e.steps,pending_images=e.pending,status='RUNNING',last_epoch=stat,session_seconds=time.monotonic()-start))
                storage();print(now(),rid,'epoch',e.epoch,'steps',e.steps,'seconds',round(training_seconds,1),'KD',round(stat['mean_KD_loss'],5),flush=True)
            assert e.steps==(95 if mode=='pilot' else 1425) and e.pending==0
            if mode=='full':assert len(list(folder.glob('val_epoch_*/evaluation.json')))==10
            m.update(status='COMPLETE',epochs=e.epoch,optimizer_steps=e.steps,session_seconds=time.monotonic()-start,peak_reserved_GiB=torch.cuda.max_memory_reserved()/2**30,teacher_state_hash=e.teacher.verify() if e.teacher else None,checkpoints={p.name:sha(p) for p in (folder/'weights').glob('*.pt')})
            if mode=='full' and seed==42:task(taskid,'DONE',str(mp)+';10 milestone predictions/threshold searches')
    except BaseException:
        m.update(status='INTERRUPTED' if isinstance(__import__('sys').exc_info()[1],KeyboardInterrupt) else 'FAILED',exception=traceback.format_exc());raise
    finally:
        m['updated_at']=now();write_json(mp,m)
        if (folder/'progress.json').exists():
            p=read_json(folder/'progress.json');p.update(status=m['status'],at=now());write_json(folder/'progress.json',p)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--arm',choices=['R0','R1'],required=True);p.add_argument('--seed',type=int,default=42);p.add_argument('--mode',choices=['pilot','full'],default='full');p.add_argument('--resume',action='store_true');p.add_argument('--micro',type=int);a=p.parse_args();run(a.arm,a.seed,a.mode,a.resume,a.micro)
