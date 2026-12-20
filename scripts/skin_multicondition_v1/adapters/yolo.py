"""YOLO26s adapter and common-metric trainer for Ultralytics 8.4.173.

No external NMS for the native one-to-one head. Explicit head/output cap=500.
Checkpoint fitness uses the shared COCO evaluator, not Ultralytics native fitness.
Resume snapshots additionally retain live fp32 model, optimizer, scheduler and RNG.
"""
import copy
import random
import time
from pathlib import Path

import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionTrainer, DetectionValidator

from ..common import DATA, LABELS, jsonl, read_json, write_json, now
from ..evaluation.evaluator import coco_metrics, validate_predictions
from .records import canonical_record  # moved verbatim in stage B; re-exported for existing callers


class CommonValidator(DetectionValidator):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        # Match DetectionTrainer.build_dataset(mode='val') in standalone replay too.
        self.args.rect=True

    def init_metrics(self, model):
        super().init_metrics(model)
        self.records=[]
        self.input_shapes=set()
        self.start_clock=time.perf_counter()
        self.canonical_gt=read_json(DATA/'coco/val.json')
        if self.args.nms is not False or not self.end2end:
            raise RuntimeError('native end-to-end inference must be active')

    def preprocess(self,batch):
        self.input_shapes.add(tuple(batch['img'].shape))
        return super().preprocess(batch)

    def update_metrics(self,preds,batch):
        for si,pred in enumerate(preds):
            pbatch=self._prepare_batch(si,batch)
            scaled=self.scale_preds(self._prepare_pred(pred),pbatch)
            h,w=pbatch['ori_shape']
            self.records.append(canonical_record(Path(pbatch['im_file']).stem,[w,h],
                scaled['bboxes'].cpu().tolist(),scaled['conf'].cpu().tolist(),scaled['cls'].cpu().tolist()))
        super().update_metrics(preds,batch)

    def get_stats(self):
        stats=super().get_stats()
        jsonl(self.save_dir/'validation_geometry_snapshot.jsonl',self.records)
        results=validate_predictions(self.canonical_gt,self.records,self.args.max_det)
        metrics=coco_metrics(self.canonical_gt,results,self.args.max_det)
        self.common_metrics=metrics
        self.common_validation_seconds=time.perf_counter()-self.start_clock
        # BaseTrainer.validate pops this fitness to drive both checkpoint and patience.
        stats['fitness']=metrics['AP50_95']
        stats['common/AP_primary']=metrics['AP50_95']
        stats['common/AP50']=metrics['AP50']
        return stats


class CommonTrainer(DetectionTrainer):
    """Full epoch-boundary resume snapshots; final_eval must not strip resume state."""
    def get_validator(self):
        args=copy.copy(self.args)
        args.batch=1
        return CommonValidator(self.test_loader,save_dir=self.save_dir,args=args,_callbacks=self.callbacks)

    def get_dataloader(self,dataset_path,batch_size=16,rank=0,mode='train'):
        return super().get_dataloader(dataset_path,1 if mode=='val' else batch_size,rank,mode)

    def validate(self):
        metrics=self.validator(self)
        metrics.pop('fitness',None)
        # BaseValidator rounds reported floats to five decimals; selection must use full AP precision.
        fitness=self.validator.common_metrics['AP50_95']
        metrics['common/AP_primary']=fitness
        if self.best_fitness is None or self.best_fitness<fitness:
            self.best_fitness=fitness
        return metrics,fitness

    def save_model(self):
        saved=super().save_model()
        if not saved:
            raise RuntimeError('checkpoint was not saved')
        resume=self.wdir/'resume.pt'
        # Trusted local checkpoint only. Preserve actual training weights, not EMA-only restart.
        ckpt=torch.load(self.last,map_location='cpu',weights_only=False)
        ckpt['model']=copy.deepcopy(self.model).float().cpu()
        ckpt['ema']=copy.deepcopy(self.ema.ema).float().cpu()
        ckpt['optimizer']=copy.deepcopy(self.optimizer.state_dict())
        ckpt['scheduler']=self.scheduler.state_dict()
        ckpt['rng']={'python':random.getstate(),'numpy':np.random.get_state(),'torch':torch.get_rng_state(),
                     'cuda':torch.cuda.get_rng_state_all(),
                     'loader':self.train_loader.generator.get_state() if self.train_loader.generator else None}
        ckpt['resume_kind']='live_model_optimizer_scheduler_scaler_rng_epoch_boundary'
        tmp=resume.with_suffix('.tmp')
        torch.save(ckpt,tmp)
        tmp.replace(resume)
        jsonl(self.save_dir/f'val_epoch_{self.epoch+1}.jsonl',self.validator.records)
        write_json(self.save_dir/f'val_epoch_{self.epoch+1}.json',self.validator.common_metrics)
        write_json(self.save_dir/'progress.json',dict(at=now(),epoch=self.epoch+1,epochs=self.epochs,
                   AP_primary=self.fitness,loss={k:float(v) for k,v in self.tloss.items()},
                   validation_seconds=self.validator.common_validation_seconds,
                   peak_allocated_gb=torch.cuda.max_memory_allocated()/1024**3,
                   peak_reserved_gb=torch.cuda.max_memory_reserved()/1024**3,
                   effective_batch=self.batch_size*self.accumulate,amp=bool(self.amp)))
        return saved

    def resume_training(self,ckpt):
        super().resume_training(ckpt)
        if ckpt is None or not self.resume:
            return
        if ckpt.get('resume_kind')!='live_model_optimizer_scheduler_scaler_rng_epoch_boundary':
            raise ValueError('resume requires our full-state snapshot')
        # Ultralytics load_checkpoint prefers EMA; overwrite with live model before continuing.
        self.model.load_state_dict(ckpt['model'].float().state_dict(),strict=True)
        self.ema.ema.load_state_dict(ckpt['ema'].float().state_dict(),strict=True)
        self.scheduler.load_state_dict(ckpt['scheduler'])
        rng=ckpt['rng']
        random.setstate(rng['python'])
        np.random.set_state(rng['numpy'])
        torch.set_rng_state(rng['torch'].cpu())
        torch.cuda.set_rng_state_all([x.cpu() for x in rng['cuda']])
        if rng['loader'] is not None:
            self.train_loader.generator.set_state(rng['loader'].cpu())
        write_json(self.save_dir/'resume_evidence.json',dict(at=now(),start_epoch_zero_based=self.start_epoch,
            optimizer_state_entries=len(self.optimizer.state),scaler_enabled=self.scaler.is_enabled(),
            scheduler_last_epoch=self.scheduler.last_epoch,live_model_restored=True,
            rng_restored=['python','numpy','torch','cuda','loader'],
            limitation='Epoch-boundary continuation; loader reset/prefetch and framework gradient-accumulation cadence mean bitwise equivalence is not claimed. Pending microbatch gradients are not restored.'))

    def final_eval(self):
        # Normal final_eval strips optimizer and revalidates framework best; retain all research artifacts.
        return


class YoloAdapter:
    def __init__(self,weights,device='0',imgsz=1280,cap=500):
        self.model=YOLO(str(weights))
        if list(self.model.names.values())!=LABELS:
            raise ValueError('checkpoint does not have canonical eight-class names')
        self.model.model.set_head_attr(max_det=cap)
        self.device,self.imgsz,self.cap=device,imgsz,cap

    def predict(self,images):
        records=[]
        for image_id,path in images:
            r=self.model.predict(str(path),device=self.device,imgsz=self.imgsz,conf=.001,max_det=self.cap,
                                 nms=False,rect=True,half=True,batch=1,verbose=False)[0]
            h,w=r.orig_shape
            records.append(canonical_record(image_id,[w,h],r.boxes.xyxy.cpu().tolist(),
                                           r.boxes.conf.cpu().tolist(),r.boxes.cls.cpu().tolist()))
        return records
