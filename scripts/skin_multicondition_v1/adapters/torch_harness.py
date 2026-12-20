"""Shared training/validation harness for torch detectors outside Ultralytics (D2-D4).

Contract with an architecture adapter (see frcnn_v2.py):
  name, family, uses_ema, clip_grad_norm
  build(pretrained: bool) -> nn.Module                      (canonical 8-class head)
  set_train_mode(model)                                     (e.g. frozen backbone BN statistics)
  optimizer(model, lr) / lr_lambda(step, steps_per_epoch, epochs)
  losses(model, images, targets) -> dict[str, Tensor]       (targets: xyxy pixels, canonical 0..7)
  predict(model, image) -> (boxes_xyxy_input, scores, canonical_classes) for one CHW [0,1] tensor
  provenance() -> dict

Checkpoint selection = shared evaluator AP_primary (cap500) on val; patience counted in epochs.
Checkpoints are plain state dicts/primitives so they load with torch.load(weights_only=True).
"""
import copy
import json
import math
import random
import time

import numpy as np
import torch

from ..common import DATA, read_json, write_json, jsonl, now
from ..evaluation.evaluator import coco_metrics, validate_predictions
from .augment import ImageCache, train_sample, inverse_resize, load_rgb, resize_long_side
from .records import canonical_record

RESUME_KIND='harness_full_state_v1'


class PilotPause(Exception):
    pass


class ModelEMA:
    """decay_t = decay*(1-exp(-updates/warmups)) (RT-DETR/Ultralytics form)."""
    def __init__(self, model, decay=0.9999, warmups=2000):
        self.module=copy.deepcopy(model).eval()
        for p in self.module.parameters():
            p.requires_grad_(False)
        self.decay,self.warmups,self.updates=decay,warmups,0

    @torch.no_grad()
    def update(self, model):
        self.updates+=1
        d=self.decay*(1-math.exp(-self.updates/self.warmups))
        msd=model.state_dict()
        for k,v in self.module.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach(),alpha=1-d)
            else:
                v.copy_(msd[k])


def to_tensor(image_rgb, device):
    return torch.from_numpy(np.ascontiguousarray(image_rgb)).to(device).permute(2,0,1).float().div_(255)


def rng_state(aug_rng):
    return dict(python=random.getstate(), numpy_global=[x.tolist() if isinstance(x,np.ndarray) else x for x in np.random.get_state()],
                torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all(), aug=aug_rng.bit_generator.state)


def restore_rng(state, aug_rng):
    py=state['python']
    random.setstate((py[0],tuple(py[1]),py[2]))
    g=state['numpy_global']
    np.random.set_state((g[0],np.array(g[1],dtype=np.uint32),g[2],g[3],g[4]))
    torch.set_rng_state(state['torch'].cpu())
    torch.cuda.set_rng_state_all([x.cpu() for x in state['cuda']])
    aug_rng.bit_generator.state=state['aug']


def predict_records(adapter, model, cache, device):
    """Batch-1 inference on cached long-side-1280 images, mapped back to original pixels."""
    records,shapes=[],set()
    model.eval()
    with torch.no_grad():
        for image_id in cache.ids:
            it=cache.items[image_id]
            x=to_tensor(it['image'],device)
            boxes,scores,classes=adapter.predict(model,x)
            shapes.add(tuple(adapter.last_input_shape))
            orig=inverse_resize(boxes,it['sx'],it['sy'],it['size'])
            records.append(canonical_record(image_id,list(it['size']),orig.tolist(),list(scores),list(classes)))
    return records,sorted(shapes)


def predict_files(adapter, model, images, device):
    """End-to-end path from file (decode, resize, forward, postprocess) for latency/reload checks."""
    out=[]
    model.eval()
    with torch.no_grad():
        for image_id,path in images:
            rgb=load_rgb(path)
            small,(sx,sy)=resize_long_side(rgb)
            boxes,scores,classes=adapter.predict(model,to_tensor(small,device))
            h,w=rgb.shape[:2]
            out.append(canonical_record(image_id,[w,h],inverse_resize(boxes,sx,sy,(w,h)).tolist(),list(scores),list(classes)))
    return out


class Harness:
    def __init__(self, adapter, run_dir, lr, epochs, patience, seed, micro_batch=2, accumulate=4,
                 amp=True, device='cuda', pause_after_first_epoch=False, log=print, horizon_epochs=None):
        self.adapter,self.run,self.lr,self.epochs,self.patience=adapter,run_dir,lr,epochs,patience
        # LR schedule horizon; defaults to the run length. Diagnostics run the first epochs of the full schedule.
        self.horizon=horizon_epochs or epochs
        self.seed,self.micro,self.acc,self.amp,self.device=seed,micro_batch,accumulate,amp,device
        self.pause,self.log=pause_after_first_epoch,log
        self.wdir=run_dir/'weights'
        self.batch_times=[]

    def setup(self, resume):
        random.seed(self.seed); np.random.seed(self.seed); torch.manual_seed(self.seed); torch.cuda.manual_seed_all(self.seed)
        torch.backends.cudnn.benchmark=False
        torch.backends.cudnn.deterministic=True
        # D023: TF32 convs shifted RT-DETR scores by up to 0.02 vs FP32 and broke reload equality.
        # Training runs under fp16 autocast (unaffected); fp32 evaluation must be true fp32.
        torch.backends.cudnn.allow_tf32=False
        torch.backends.cuda.matmul.allow_tf32=False
        self.aug_rng=np.random.default_rng(self.seed)
        self.train_coco=read_json(DATA/'coco/train.json')
        self.val_coco=read_json(DATA/'coco/val.json')
        t=time.perf_counter()
        self.train_cache=ImageCache(self.train_coco,DATA)
        self.val_cache=ImageCache(self.val_coco,DATA)
        self.cache_seconds=time.perf_counter()-t
        self.model=self.adapter.build(pretrained=not resume).to(self.device)
        # Re-assert after build: importing external code may flip global numerics
        # (rfdetr/detr.py calls torch.set_float32_matmul_precision('high') at import, D025).
        torch.backends.cudnn.allow_tf32=False
        torch.backends.cuda.matmul.allow_tf32=False
        self.optimizer=self.adapter.optimizer(self.model,self.lr)
        self.steps_per_epoch=math.ceil(math.ceil(len(self.train_cache.ids)/self.micro)/self.acc)
        self.scheduler=torch.optim.lr_scheduler.LambdaLR(self.optimizer,
            lambda step:self.adapter.lr_lambda(step,self.steps_per_epoch,self.horizon))
        self.scaler=torch.amp.GradScaler('cuda',enabled=self.amp)
        self.ema=ModelEMA(self.model,**self.adapter.ema_args) if self.adapter.uses_ema else None
        self.state=dict(epoch=0,best_ap=None,best_epoch=None,bad_epochs=0,history=[],optimizer_steps=0)
        if resume:
            ck=torch.load(self.wdir/'last.pt',map_location='cpu',weights_only=True)
            if ck['resume_kind']!=RESUME_KIND or ck['adapter']!=self.adapter.name:
                raise ValueError('resume requires this harness full-state snapshot of the same adapter')
            self.model.load_state_dict(ck['model'],strict=True)
            self.optimizer.load_state_dict(ck['optimizer'])
            self.scheduler.load_state_dict(ck['scheduler'])
            self.scaler.load_state_dict(ck['scaler'])
            if self.ema:
                self.ema.module.load_state_dict(ck['ema'],strict=True)
                self.ema.updates=ck['ema_updates']
            self.state=ck['state']
            restore_rng(ck['rng'],self.aug_rng)
            self.resume_evidence=dict(at=now(),start_epoch_zero_based=self.state['epoch'],
                optimizer_state_entries=len(self.optimizer.state),scaler_enabled=self.scaler.is_enabled(),
                scaler_scale=float(self.scaler.get_scale()) if self.amp else None,
                scheduler_last_epoch=self.scheduler.last_epoch,optimizer_steps=self.state['optimizer_steps'],
                ema_updates=self.ema.updates if self.ema else None,live_model_restored=True,
                rng_restored=['python','numpy_global','torch','cuda','augmentation'])
            write_json(self.run/'resume_evidence.json',self.resume_evidence)

    def eval_model(self):
        return self.ema.module if self.ema else self.model

    def _batch(self, ids):
        images,targets=[],[]
        for i in ids:
            it=self.train_cache.items[i]
            img,boxes,classes=train_sample(it['image'],it['boxes'],it['classes'],self.aug_rng)
            images.append(to_tensor(img,self.device))
            targets.append(dict(boxes=torch.as_tensor(boxes,dtype=torch.float32,device=self.device).reshape(-1,4),
                                labels=torch.as_tensor(classes,dtype=torch.int64,device=self.device)))
        return images,targets

    def train_epoch(self):
        self.model.train()
        self.adapter.set_train_mode(self.model)
        order=self.aug_rng.permutation(self.train_cache.ids)
        batches=[order[i:i+self.micro] for i in range(0,len(order),self.micro)]
        sums,count=dict(),0
        self.optimizer.zero_grad(set_to_none=True)
        log=(self.run/'train_batches.jsonl').open('a',encoding='utf-8')
        for b,ids in enumerate(batches):
            images,targets=self._batch(ids)
            with torch.autocast('cuda',dtype=torch.float16,enabled=self.amp):
                losses=self.adapter.losses(self.model,images,targets)
            total=sum(losses.values())
            values={k:float(v.detach()) for k,v in losses.items()}
            row=dict(epoch=self.state['epoch']+1,batch=b,image_ids=[int(i) for i in ids],
                     gt=[int(len(t['labels'])) for t in targets],loss=values,lr=self.optimizer.param_groups[0]['lr'])
            if not all(math.isfinite(v) for v in values.values()):
                log.write(json.dumps(dict(row,status='non_finite'))+'\n'); log.close()
                raise RuntimeError(f'non-finite loss epoch{self.state["epoch"]+1} batch{b}: {values}')
            self.scaler.scale(total/self.acc).backward()
            if (b+1)%self.acc==0 or b==len(batches)-1:
                # Unscale every step so the logged gradient norm is in true units (clipping optional).
                self.scaler.unscale_(self.optimizer)
                norm=torch.nn.utils.clip_grad_norm_(self.model.parameters(),
                                                    self.adapter.clip_grad_norm or float('inf'))
                row.update(grad_norm_before_clip=float(norm),scaler_scale=float(self.scaler.get_scale()))
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad(set_to_none=True)
                self.scheduler.step()
                self.state['optimizer_steps']+=1
                if self.ema:
                    self.ema.update(self.model)
            for k,v in values.items():
                sums[k]=sums.get(k,0.)+v
            count+=1
            torch.cuda.synchronize()
            self.batch_times.append(time.perf_counter())
            row['allocated_gb']=torch.cuda.memory_allocated()/1024**3
            row['max_allocated_gb_so_far']=torch.cuda.max_memory_allocated()/1024**3
            row['max_reserved_gb_so_far']=torch.cuda.max_memory_reserved()/1024**3
            log.write(json.dumps(row)+'\n')
        log.close()
        return {k:v/count for k,v in sums.items()}

    def validate(self):
        t=time.perf_counter()
        records,shapes=predict_records(self.adapter,self.eval_model(),self.val_cache,self.device)
        metrics=coco_metrics(self.val_coco,validate_predictions(self.val_coco,records,500),500)
        return records,metrics,shapes,time.perf_counter()-t

    def save(self, epoch_metrics, records, improved):
        self.wdir.mkdir(parents=True,exist_ok=True)
        ck=dict(resume_kind=RESUME_KIND,adapter=self.adapter.name,model=self.model.state_dict(),
                ema=self.ema.module.state_dict() if self.ema else None,ema_updates=self.ema.updates if self.ema else None,
                optimizer=self.optimizer.state_dict(),scheduler=self.scheduler.state_dict(),scaler=self.scaler.state_dict(),
                rng=rng_state(self.aug_rng),state=self.state,at=now())
        tmp=self.wdir/'last.tmp'
        torch.save(ck,tmp)
        tmp.replace(self.wdir/'last.pt')
        if improved:
            best=dict(adapter=self.adapter.name,model=self.eval_model().state_dict(),epoch=self.state['epoch'],
                      AP_primary=self.state['best_ap'],weights_kind='ema' if self.ema else 'live',at=now())
            tmp=self.wdir/'best.tmp'
            torch.save(best,tmp)
            tmp.replace(self.wdir/'best.pt')
        e=self.state['epoch']
        jsonl(self.run/f'val_epoch_{e}.jsonl',records)
        write_json(self.run/f'val_epoch_{e}.json',epoch_metrics)

    def fit(self):
        while self.state['epoch']<self.epochs:
            t=time.perf_counter()
            loss=self.train_epoch()
            train_seconds=time.perf_counter()-t
            records,metrics,shapes,val_seconds=self.validate()
            self.state['epoch']+=1
            ap=metrics['AP50_95']
            improved=self.state['best_ap'] is None or ap>self.state['best_ap']
            if improved:
                self.state.update(best_ap=ap,best_epoch=self.state['epoch'],bad_epochs=0)
            else:
                self.state['bad_epochs']+=1
            row=dict(epoch=self.state['epoch'],loss=loss,AP_primary=ap,AP50=metrics['AP50'],train_seconds=train_seconds,
                     validation_seconds=val_seconds,val_input_shapes=[list(s) for s in shapes],
                     lr=[g['lr'] for g in self.optimizer.param_groups],optimizer_steps=self.state['optimizer_steps'],
                     peak_allocated_gb=torch.cuda.max_memory_allocated()/1024**3,
                     peak_reserved_gb=torch.cuda.max_memory_reserved()/1024**3,at=now())
            self.state['history'].append(row)
            self.save(metrics,records,improved)
            write_json(self.run/'progress.json',dict(row,epochs=self.epochs,best_epoch=self.state['best_epoch'],
                       best_AP_primary=self.state['best_ap'],bad_epochs=self.state['bad_epochs']))
            self.log(f"epoch {row['epoch']}/{self.epochs} loss={sum(loss.values()):.4f} AP={ap:.6f} "
                     f"train={train_seconds:.1f}s val={val_seconds:.1f}s best={self.state['best_epoch']}",flush=True)
            if self.state['bad_epochs']>=self.patience:
                self.state['stopped']='patience'
                return 'EARLY_STOPPED'
            if self.pause and self.state['epoch']==1:
                raise PilotPause('Intentional pause after saved epoch 1; resume in a new process')
        return 'TRAINED'


def latency(adapter, model, images, device, warmup=5, repeats=3):
    """Batch1, CUDA-synchronized. model_only = forward+native postprocess on a prepared tensor;
    end_to_end adds file read/decode/RGB/resize/tensor and canonical mapping."""
    model.eval()
    prepared=[]
    for image_id,path in images:
        small,_=resize_long_side(load_rgb(path))
        prepared.append(to_tensor(small,device))
    with torch.no_grad():
        for x in prepared[:warmup]:
            adapter.predict(model,x)
        torch.cuda.synchronize()
        model_ms,e2e_ms=[],[]
        for _ in range(repeats):
            for x in prepared:
                torch.cuda.synchronize(); t=time.perf_counter()
                adapter.predict(model,x)
                torch.cuda.synchronize(); model_ms.append((time.perf_counter()-t)*1000)
            for item in images:
                torch.cuda.synchronize(); t=time.perf_counter()
                predict_files(adapter,model,[item],device)
                torch.cuda.synchronize(); e2e_ms.append((time.perf_counter()-t)*1000)
    pct=lambda a,q:float(np.percentile(a,q))
    return dict(batch=1,warmup=warmup,repeats=repeats,images=len(images),measurements=len(model_ms),
                model_only_ms=dict(p50=pct(model_ms,50),p95=pct(model_ms,95)),
                end_to_end_ms=dict(p50=pct(e2e_ms,50),p95=pct(e2e_ms,95)),
                synchronize_cuda=True,device=torch.cuda.get_device_name(0))
