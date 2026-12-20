"""Bounded v2 training; virtual data, full-state last checkpoint and fixed-profile AP500."""
import argparse
import copy
import gc
import os
import time
import traceback
import torch
from ultralytics import YOLO
from ultralytics.data.build import InfiniteDataLoader
from .common import *
from .virtual_data import VirtualDataset,ParentSampler
from .inference import Predictor
from scripts.skin_multicondition_v1.adapters.yolo import CommonTrainer
from scripts.skin_multicondition_v1.error_analysis import gt_by_image
from scripts.skin_multicondition_v1.finetune_data import clipped_targets
from scripts.skin_multicondition_v1.evaluation.evaluator import coco_metrics,validate_predictions


class Trainer(CommonTrainer):
    def get_dataloader(self,dataset_path,batch_size=16,rank=0,mode='train'):
        manifest=read_json(self.save_dir/'run_manifest.json')
        if mode=='train':rows=read_jsonl(REPORT/'virtual_crops.jsonl')
        else:
            coco=read_json(DATA/'coco/val.json');gts=gt_by_image(coco);rows=[]
            for im in coco['images']:
                win=[0,0,im['width'],im['height']];labels,_=clipped_targets(gts[im['id']],win)
                rows.append(dict(id=f"val_{im['id']}",kind='full',tile_size=0,parent_image_id=im['id'],window=win,annotations=labels,source=str(DATA/im['file_name'])))
        ds=VirtualDataset(rows,img_path='virtual',imgsz=self.args.imgsz,cache=False,augment=mode=='train',hyp=self.args,
            rect=False,batch_size=batch_size if mode=='train' else 1,stride=32,data=self.data,task='detect')
        generator=torch.Generator().manual_seed(self.args.seed)
        sampler=ParentSampler(rows,generator,manifest['data_recipe']) if mode=='train' else None
        return InfiniteDataLoader(ds,batch_size=batch_size if mode=='train' else 1,sampler=sampler,num_workers=0,
            collate_fn=ds.collate_fn,generator=generator,pin_memory=True)

    def validate(self):
        cfg=read_json(CONFIG/'protocol.yaml');start=time.perf_counter();path=self.save_dir/'validation_model.pt'
        torch.save(dict(model=copy.deepcopy(self.ema.ema).half().cpu(),ema=None,train_args=vars(self.args),epoch=self.epoch,
                        version=__import__('ultralytics').__version__),path)
        predictor=Predictor(path,cfg['validation_profile']);coco=read_json(DATA/'coco/val.json')
        records=[predictor.predict(im)[0] for im in coco['images']]
        metrics=coco_metrics(coco,validate_predictions(coco,records,500),500)
        del predictor;gc.collect();torch.cuda.empty_cache();path.unlink()
        self.validator.records=records;self.validator.common_metrics=metrics;self.validator.common_validation_seconds=time.perf_counter()-start
        fitness=metrics['AP50_95']
        if self.best_fitness is None or fitness>self.best_fitness:self.best_fitness=fitness
        print(now(),'V2 epoch',self.epoch+1,'AP500',fitness,flush=True)
        return {'common/AP_primary':fitness,'common/AP50':metrics['AP50']},fitness

    def save_model(self):
        result=super().save_model()
        # Replace this run's transient framework last with the full-state snapshot; only best/last persist.
        (self.wdir/'resume.pt').replace(self.last)
        return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--recipe',choices=['S','M','CAP'],required=True);p.add_argument('--data-recipe',choices=['S','M'],default='S')
    p.add_argument('--seed',type=int,default=42);p.add_argument('--mode',choices=['pilot','full'],default='full');p.add_argument('--run-id',required=True)
    p.add_argument('--resume',action='store_true');p.add_argument('--pause-after-one',action='store_true');a=p.parse_args()
    storage_gate();cfg=read_json(CONFIG/'protocol.yaml');assert sha(CONFIG/'protocol.yaml')==read_json(REPORT/'protocol_lock.json')['protocol_sha256']
    assert sha(REPORT/'virtual_crops.jsonl')==cfg['virtual_manifest_sha256'];assert sha(cfg['weights'])==cfg['weights_sha256']
    assert Path(a.run_id).name==a.run_id and a.run_id.startswith('skin_multicondition_v2_')
    RUNS.mkdir(exist_ok=True);run=RUNS/a.run_id;path=run/'run_manifest.json';category='pilot' if a.mode=='pilot' else 'search' if a.seed==42 else 'confirmation'
    if not a.resume:
        assert not run.exists(),'Never overwrite a run'
        previous=[read_json(p) for p in RUNS.glob('*/run_manifest.json')]
        assert sum(m['budget_category']==category for m in previous)<{'pilot':2,'search':3,'confirmation':2}[category]
        if a.mode=='full':assert sum(m['mode']=='full' for m in previous)<5
        if a.mode=='full':assert read_json(REPORT/('capacity_pilot.json' if a.recipe=='CAP' else 'pilot.json'))['status']=='PASS'
        initial=read_json(REPORT/'capacity_trial.json')['weights'] if a.recipe=='CAP' else cfg['weights']
        run.mkdir();m=dict(at=now(),run_id=a.run_id,status='INITIALIZING',recipe=a.recipe,data_recipe=a.data_recipe if a.recipe=='CAP' else a.recipe,
            seed=a.seed,mode=a.mode,budget_category=category,initial_weights=str(initial),initial_weights_sha256=sha(initial),
            protocol_sha256=sha(CONFIG/'protocol.yaml'),virtual_manifest_sha256=cfg['virtual_manifest_sha256'],exceptions=[],resume_history=[],
            code_hashes={str(f.relative_to(ROOT)):sha(f) for f in (ROOT/'scripts/skin_multicondition_v2').glob('*.py')})
    else:
        m=read_json(path);assert m['status'] in ['FAILED','INTERRUPTED','RUNNING'];assert m['protocol_sha256']==sha(CONFIG/'protocol.yaml')
        m['resume_history'].append(dict(at=now(),checkpoint_sha256=sha(run/'weights/last.pt')))
    m.update(status='RUNNING',pid=os.getpid());write_json(path,m)
    settings=dict(cfg['augmentation']);settings.update(data=cfg['source_data'],project=str(RUNS),name=a.run_id,exist_ok=True,
        device='0',seed=a.seed,epochs=2 if a.mode=='pilot' else 30,patience=8,lr0=.0001 if a.recipe=='CAP' else .00005,
        plots=False,workers=0,max_det=2000,batch=1 if a.recipe=='CAP' else 2,nbs=8,save=True,val=True,save_period=-1,cache=False)
    start=time.perf_counter()
    try:
        with gpu_lock(a.run_id):
            torch.cuda.reset_peak_memory_stats();weight=run/'weights/last.pt' if a.resume else m['initial_weights'];model=YOLO(str(weight))
            if a.pause_after_one:
                assert a.mode=='pilot' and not a.resume
                def pause(trainer):
                    if trainer.epoch==0:raise KeyboardInterrupt('Planned v2 epoch-boundary resume check')
                model.add_callback('on_model_save',pause)
            if a.resume:model.train(trainer=Trainer,resume=str(weight))
            else:model.train(trainer=Trainer,**settings)
            hist=[dict(epoch=int(f.stem.split('_')[-1]),**read_json(f)) for f in run.glob('val_epoch_*.json')];best=max(hist,key=lambda h:(h['AP50_95'],-h['epoch']))
            m.update(status='COMPLETE',history=hist,actual_epochs=len(hist),best_epoch=best['epoch'],best_AP500=best['AP50_95'],
                peak_reserved_gb=torch.cuda.max_memory_reserved()/1024**3,wall_seconds=time.perf_counter()-start,
                checkpoints={f.name:sha(f) for f in (run/'weights').glob('*.pt')})
    except KeyboardInterrupt:m['status']='INTERRUPTED';raise
    except Exception:
        m['status']='FAILED';m['exceptions'].append(dict(at=now(),traceback=traceback.format_exc()));raise
    finally:m['updated_at']=now();write_json(path,m);print('V2 run',a.run_id,m['status'],flush=True)


if __name__=='__main__':main()
