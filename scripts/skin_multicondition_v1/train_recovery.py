"""RR04 bounded fine-tuning: parent-balanced full-image/tile mixture, real deployment-profile validation."""
import argparse
import copy
import gc
import os
import time
import traceback
from pathlib import Path

import numpy as np
import torch
import yaml
from ultralytics import YOLO
from ultralytics.data.build import InfiniteDataLoader

from .common import ROOT, DATA, CONFIG, REPORT, RUNS, now, sha, read_json, read_jsonl, write_json, gpu_lock, code_snapshot
from .adapters.yolo import CommonTrainer
from .recall_recovery import RR, CFG, Predictor, capped
from .evaluation.evaluator import coco_metrics, validate_predictions
from .finetune_data import POOL

FTCFG=CONFIG/'recall_recovery_finetune_v1.json'


class ParentSampler(torch.utils.data.Sampler):
    def __init__(self,files,rows,generator):
        self.generator=generator; self.full=[]; self.tiles={}
        meta={r['id']:r for r in rows}
        for i,f in enumerate(files):
            r=meta[Path(f).stem]
            if r['kind']=='full': self.full.append(i)
            else: self.tiles.setdefault(r['parent_image_id'],[]).append(i)
        assert len(self.full)==190 and self.tiles

    def __len__(self): return len(self.full)*2

    def __iter__(self):
        parents=sorted(self.tiles); ids=list(self.full)
        for _ in self.full:
            parent=parents[int(torch.randint(len(parents),(1,),generator=self.generator))]
            pool=self.tiles[parent]
            ids.append(pool[int(torch.randint(len(pool),(1,),generator=self.generator))])
        order=torch.randperm(len(ids),generator=self.generator).tolist()
        return iter([ids[i] for i in order])


class TileAwareDataset(torch.utils.data.Dataset):
    def __init__(self,dataset,hyp):
        self.dataset=dataset
        tile_hyp=copy.deepcopy(hyp); tile_hyp.translate=0.; tile_hyp.scale=0.
        self.tile_transforms=dataset.build_transforms(tile_hyp)

    def __getattr__(self,key): return getattr(self.dataset,key)
    def __len__(self): return len(self.dataset)
    def __getitem__(self,index):
        if Path(self.dataset.im_files[index]).stem.startswith('tile_'):
            return self.tile_transforms(self.dataset.get_image_and_label(index))
        return self.dataset[index]


class RecoveryTrainer(CommonTrainer):
    def get_dataloader(self,dataset_path,batch_size=16,rank=0,mode='train'):
        if mode!='train': return super().get_dataloader(dataset_path,batch_size,rank,mode)
        ds=TileAwareDataset(self.build_dataset(dataset_path,mode,batch_size),self.args)
        generator=torch.Generator().manual_seed(self.args.seed)
        sampler=ParentSampler(ds.im_files,read_jsonl(POOL/'manifest.jsonl'),generator)
        return InfiniteDataLoader(ds,batch_size=batch_size,sampler=sampler,num_workers=0,collate_fn=ds.collate_fn,
                                  generator=generator,pin_memory=True)

    def validate(self):
        config=read_json(FTCFG); start=time.perf_counter()
        path=self.save_dir/'validation_model.pt'
        torch.save(dict(model=copy.deepcopy(self.ema.ema).half().cpu(),ema=None,train_args=vars(self.args),
                        epoch=self.epoch,version=__import__('ultralytics').__version__),path)
        predictor=Predictor(path,config['validation_profile'])
        coco=read_json(DATA/'coco/val.json')
        records=capped([predictor.predict(im)[0] for im in coco['images']],500)
        metrics=coco_metrics(coco,validate_predictions(coco,records,500),500)
        predictor.model.model._forward_pre_hooks.clear(); del predictor; gc.collect(); torch.cuda.empty_cache()
        self.validator.records=records; self.validator.common_metrics=metrics
        self.validator.common_validation_seconds=time.perf_counter()-start
        fitness=metrics['AP50_95']
        if self.best_fitness is None or fitness>self.best_fitness: self.best_fitness=fitness
        print(now(),'RR validation',self.epoch+1,'AP500',fitness,'seconds',self.validator.common_validation_seconds,flush=True)
        return {'common/AP_primary':fitness,'common/AP50':metrics['AP50']},fitness


def lock_config():
    assert read_json(RR/'finetune_eligibility.json')['status']=='ACTIVATED'
    if FTCFG.exists(): return
    choice=read_json(RR/'finetune_eligibility.json')['candidate_tile']
    base=read_json(CFG)
    profile=read_json(RR/'profiles'/f'{choice}.json')['profile']
    qa=read_json(POOL/'qa.json')
    write_json(FTCFG,dict(at=now(),weights=base['weights'],weights_sha256=sha(base['weights']),
        data=str(POOL/'data.yaml'),pool_manifest_sha256=qa['manifest_sha256'],validation_profile=profile,
        checkpoint_metric='common AP500 on frozen full+tile deployment profile, validation only',
        recipes={'A':.0001,'B':.00005},epochs=30,patience=8,pilot_epochs=2,max_pilots=2,max_search_runs=2,max_confirmation_runs=2,
        micro_batch=2,effective_batch=8,AMP=True,weight_decay=.0005,samples_per_epoch=380,
        seed42_protocol='190 full images + 190 parent-first sampled tiles per epoch',
        tile_augmentation='recipe A except scale/translate=0; no mosaic/mixup/copy-paste',
        evaluation_rules='RR protocol 27.4; no extra search after seeds43/44'))


def main():
    p=argparse.ArgumentParser(); p.add_argument('--recipe',choices=['A','B'],default='A'); p.add_argument('--seed',type=int,default=42)
    p.add_argument('--mode',choices=['pilot','full'],default='pilot'); p.add_argument('--run-id',required=True)
    p.add_argument('--resume',action='store_true'); p.add_argument('--pause-after-one',action='store_true'); a=p.parse_args()
    assert Path(a.run_id).name==a.run_id and a.run_id.startswith('skin_multicondition_v1_rr_ft_')
    lock_config(); config=read_json(FTCFG); run=RUNS/a.run_id; manifest=run/'run_manifest.json'
    assert sha(POOL/'manifest.jsonl')==config['pool_manifest_sha256'] and sha(config['weights'])==config['weights_sha256']
    if not a.resume:
        assert not run.exists(),'Never overwrite a previous run'
        previous=[read_json(f) for f in RUNS.glob('skin_multicondition_v1_rr_ft_*/run_manifest.json')]
        key='pilot' if a.mode=='pilot' else 'search' if a.seed==42 else 'confirmation'
        limit={'pilot':2,'search':2,'confirmation':2}[key]
        assert sum(m.get('budget_category')==key for m in previous)<limit,'Fine-tune budget exhausted'
        run.mkdir()
        m=dict(run_id=a.run_id,status='INITIALIZING',at=now(),mode=a.mode,recipe=a.recipe,seed=a.seed,budget_category=key,
               config_sha256=sha(FTCFG),initial_weights_sha256=config['weights_sha256'],pool_manifest_sha256=config['pool_manifest_sha256'],
               code_snapshot=code_snapshot(),exceptions=[],resume_history=[])
    else:
        m=read_json(manifest); assert m['status'] in ['FAILED','INTERRUPTED','RUNNING']
        m['resume_history'].append(dict(at=now(),checkpoint_sha256=sha(run/'weights/resume.pt')))
    m.update(status='RUNNING',pid=os.getpid()); write_json(manifest,m)
    settings=dict(yaml.safe_load((CONFIG/'benchmark.yaml').read_text())['yolo_recipe_A'])
    settings.update(data=config['data'],project=str(RUNS),name=a.run_id,exist_ok=True,device='0',seed=a.seed,
                    epochs=2 if a.mode=='pilot' else 30,patience=8,lr0=config['recipes'][a.recipe],plots=False,workers=0,
                    max_det=2000,batch=2,nbs=8,save=True,val=True)
    start=time.perf_counter()
    try:
        with gpu_lock(a.run_id):
            torch.cuda.reset_peak_memory_stats()
            path=run/'weights/resume.pt' if a.resume else config['weights']
            model=YOLO(str(path))
            if a.pause_after_one:
                assert a.mode=='pilot' and not a.resume
                def pause(trainer):
                    if trainer.epoch==0: raise KeyboardInterrupt('Planned epoch-boundary pilot save/resume check')
                model.add_callback('on_model_save',pause)
            if a.resume: model.train(trainer=RecoveryTrainer,resume=str(path))
            else: model.train(trainer=RecoveryTrainer,**settings)
            history=[dict(epoch=int(f.stem.split('_')[-1]),**read_json(f)) for f in run.glob('val_epoch_*.json')]
            best=max(history,key=lambda h:(h['AP50_95'],-h['epoch']))
            m.update(status='COMPLETE',history=history,actual_epochs=len(history),best_epoch=best['epoch'],best_AP500=best['AP50_95'],
                     peak_reserved_gb=torch.cuda.max_memory_reserved()/1024**3,wall_seconds=time.perf_counter()-start,
                     checkpoints={f.name:sha(f) for f in (run/'weights').glob('*.pt')},
                     convergence_warning=best['epoch']>=len(history)-1)
    except KeyboardInterrupt:
        m['status']='INTERRUPTED'; raise
    except Exception:
        m['status']='FAILED'; m['exceptions'].append(dict(at=now(),traceback=traceback.format_exc())); raise
    finally:
        m['updated_at']=now(); write_json(manifest,m); print('Fine-tune run state',m['status'],flush=True)


if __name__=='__main__': main()
