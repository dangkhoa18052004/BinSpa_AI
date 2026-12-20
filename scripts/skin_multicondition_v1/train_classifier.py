"""P18: train one auxiliary crop classifier C1–C4 under classifier_branch.yaml.

python -m scripts.skin_multicondition_v1.train_classifier --clf C1 --recipe A --seed 42 --mode full --phase first --run-id skin_multicondition_v1_clf_C1_A_s42_full_<id>
--mode pilot runs 1 epoch (timing/VRAM only, not used for selection). --phase resume continues from last.pt.
Train crops: gt_jitter + oof_proposal (train images only). Selection: val-crop macro-F1. Test is never read.
"""
import argparse
import math
import os
import random
import time
import traceback
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision
import yaml
from torch import nn
from torchvision.transforms import v2

from .common import DATA, CONFIG, RUNS, LABELS, now, sha, read_json, read_jsonl, write_json, code_snapshot, gpu_lock

CROPS=DATA/'crops_v1'
MEAN=torch.tensor([0.485,0.456,0.406]).view(1,3,1,1)
STD=torch.tensor([0.229,0.224,0.225]).view(1,3,1,1)
HEADS={'efficientnet_b0':lambda m:('classifier.1',m.classifier[1].in_features),
       'convnext_tiny':lambda m:('classifier.2',m.classifier[2].in_features),
       'densenet121':lambda m:('classifier',m.classifier.in_features),
       'swin_t':lambda m:('head',m.head.in_features)}


def protocol():
    return yaml.safe_load((CONFIG/'classifier_branch.yaml').read_text(encoding='utf-8'))


def rows_for(split):
    parts=['gt_jitter','oof_proposal'] if split=='train' else ['val_proposal']
    rows=[r for p in parts for r in read_jsonl(CROPS/f'{p}.jsonl') if r['status']=='used']
    assert all(r['split']==split for r in rows)
    return rows


class CropSet(torch.utils.data.Dataset):
    def __init__(self, rows, train):
        self.rows,self.train=rows,train
        self.jitter=v2.ColorJitter(0.2,0.2,0.1,0.02)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r=self.rows[i]
        img=cv2.imread(str(CROPS/r['split']/f"{r['crop_id']}.jpg"),cv2.IMREAD_COLOR)
        x=torch.from_numpy(cv2.cvtColor(img,cv2.COLOR_BGR2RGB)).permute(2,0,1).contiguous()
        if self.train:
            if random.random()<.5: x=x.flip(2)
            if random.random()<.5: x=x.flip(1)
            x=torch.rot90(x,random.randrange(4),(1,2))
            x=self.jitter(x)
        return x,r['label']


def seed_worker(worker_id):
    s=torch.initial_seed()%2**32
    random.seed(s); np.random.seed(s)


def build_model(arch, weights_name, pretrained=True):
    ctor=getattr(torchvision.models,arch)
    weights=torchvision.models.get_model_weights(arch)[weights_name] if pretrained else None
    m=ctor(weights=weights)
    name,dim=HEADS[arch](m)
    parent=m
    *path,last=name.split('.')
    for p in path:
        parent=getattr(parent,p) if not p.isdigit() else parent[int(p)]
    lin=nn.Linear(dim,len(LABELS))
    if last.isdigit(): parent[int(last)]=lin
    else: setattr(parent,last,lin)
    info=None
    if pretrained:
        f=Path(torch.hub.get_dir())/'checkpoints'/Path(weights.url).name
        info=dict(weights=f'{arch}.{weights_name}',url=weights.url,file=str(f),sha256=sha(f))
    return m,info


def macro_f1(y, p, k=8):
    cm=np.zeros((k,k),int)
    for a,b in zip(y,p): cm[a,b]+=1
    f1=[]
    for c in range(k):
        tp=cm[c,c]; fp=cm[:,c].sum()-tp; fn=cm[c].sum()-tp
        f1.append(2*tp/(2*tp+fp+fn) if (2*tp+fp+fn) else None)
    valid=[f for f in f1 if f is not None]
    return float(np.mean(valid)),f1,cm


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    probs,ys=[],[]
    for x,y in loader:
        x=((x.to(device).float()/255)-MEAN.to(device))/STD.to(device)
        with torch.autocast('cuda',dtype=torch.float16):
            logits=model(x)
        probs.append(torch.softmax(logits.float(),1).cpu()); ys.append(y)
    probs=torch.cat(probs).numpy(); ys=torch.cat(ys).numpy()
    mf1,f1,cm=macro_f1(ys,probs.argmax(1))
    return dict(macro_F1=mf1,per_class_F1=dict(zip(LABELS,f1)),accuracy=float((probs.argmax(1)==ys).mean()),confusion=cm.tolist()),probs


def param_groups(model, wd):
    decay,no=[],[]
    for n,p in model.named_parameters():
        (no if p.ndim<=1 or n.endswith('.bias') else decay).append(p)
    return [dict(params=decay,weight_decay=wd),dict(params=no,weight_decay=0.)]


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--clf',choices=['C1','C2','C3','C4'],required=True)
    ap.add_argument('--recipe',choices=['A','B'],required=True)
    ap.add_argument('--seed',type=int,required=True)
    ap.add_argument('--mode',choices=['pilot','full'],required=True)
    ap.add_argument('--phase',choices=['first','resume'],required=True)
    ap.add_argument('--run-id',required=True)
    ap.add_argument('--workers',type=int,default=6)
    a=ap.parse_args()
    cfg=protocol()
    prefix=f'skin_multicondition_v1_clf_{a.clf}_{a.recipe}_s{a.seed}_{a.mode}_'
    if Path(a.run_id).name!=a.run_id or not a.run_id.startswith(prefix):
        raise ValueError(f'run_id must start with {prefix}')
    if a.seed not in [42,*cfg['budget']['finalist_seeds']]:
        raise ValueError('seed outside locked budget')
    spec=cfg['classifiers'][a.clf]; rc=cfg['recipe_common']
    lr=spec['lr']*cfg[f'recipe_{a.recipe}']['lr_multiplier']
    epochs=1 if a.mode=='pilot' else rc['epochs']
    run=RUNS/a.run_id; mpath=run/'run_manifest.json'
    train_rows,val_rows=rows_for('train'),rows_for('val')
    if a.phase=='first':
        if run.exists(): raise RuntimeError('Run exists; never overwrite')
        run.mkdir(parents=True)
        manifest=dict(run_id=a.run_id,status='INITIALIZING',task='P18_classifier_pilot' if a.mode=='pilot' else 'P18_classifier',
                      clf=a.clf,arch=spec['arch'],recipe=a.recipe,seed=a.seed,mode=a.mode,lr=lr,at=now(),
                      protocol_sha256=sha(CONFIG/'classifier_branch.yaml'),crops_qa_sha256=sha(CROPS/'crops_qa.json'),
                      crop_manifests={p:sha(CROPS/f'{p}.jsonl') for p in ('gt_jitter','oof_proposal','val_proposal')},
                      train_crops=len(train_rows),val_crops=len(val_rows),train_class_counts=dict(Counter(LABELS[r['label']] for r in train_rows)),
                      code_snapshot=code_snapshot(),torch=torch.__version__,torchvision=torchvision.__version__,
                      settings=dict(rc,epochs=epochs,lr=lr),history=[],resume_history=[],exceptions=[])
    else:
        manifest=read_json(mpath)
        if manifest['status'] not in ('FAILED','INTERRUPTED','RUNNING'): raise RuntimeError(f"not resumable from {manifest['status']}")
        if manifest['status']=='RUNNING':
            import psutil
            if psutil.pid_exists(manifest.get('pid',-1)): raise RuntimeError('owner may be alive')
        manifest['resume_history'].append(dict(at=now(),pid=os.getpid(),checkpoint_sha256=sha(run/'last.pt')))
    manifest.update(status='RUNNING',pid=os.getpid(),command=' '.join(['python -m scripts.skin_multicondition_v1.train_classifier',
                    f'--clf {a.clf} --recipe {a.recipe} --seed {a.seed} --mode {a.mode} --phase {a.phase} --run-id {a.run_id}']))
    write_json(mpath,manifest)
    try:
        with gpu_lock(a.run_id):
            device='cuda'
            torch.backends.cudnn.benchmark=False; torch.backends.cudnn.deterministic=True
            random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
            model,info=build_model(spec['arch'],spec['weights'],pretrained=a.phase=='first')
            if info: manifest['pretrained']=info
            model.to(device).to(memory_format=torch.channels_last)
            freq=Counter(r['label'] for r in train_rows)
            weights=torch.tensor([freq[r['label']]**-0.5 for r in train_rows],dtype=torch.double)
            gen=torch.Generator().manual_seed(a.seed)
            sampler=torch.utils.data.WeightedRandomSampler(weights,len(train_rows),replacement=True,generator=gen)
            train_loader=torch.utils.data.DataLoader(CropSet(train_rows,True),batch_size=rc['batch'],sampler=sampler,num_workers=a.workers,
                                                     worker_init_fn=seed_worker,persistent_workers=a.workers>0,drop_last=True,pin_memory=True)
            val_loader=torch.utils.data.DataLoader(CropSet(val_rows,False),batch_size=128,shuffle=False,num_workers=a.workers,persistent_workers=a.workers>0)
            opt=torch.optim.AdamW(param_groups(model,rc['weight_decay']),lr=lr)
            steps=len(train_loader); total=epochs*steps
            lam=lambda s: (0.01+0.99*s/steps) if s<steps else 0.01+0.99*0.5*(1+math.cos(math.pi*(s-steps)/max(1,total-steps)))
            sched=torch.optim.lr_scheduler.LambdaLR(opt,lam)
            scaler=torch.amp.GradScaler('cuda')
            crit=nn.CrossEntropyLoss(label_smoothing=rc['label_smoothing'])
            start,best,bad=0,-1.,0
            if a.phase=='resume':
                ck=torch.load(run/'last.pt',map_location='cpu',weights_only=False)   # our own trusted full-state checkpoint
                model.load_state_dict(ck['model']); opt.load_state_dict(ck['opt']); sched.load_state_dict(ck['sched']); scaler.load_state_dict(ck['scaler'])
                start,best,bad=ck['epoch'],ck['best'],ck['bad']
                random.setstate(ck['rng']['py']); np.random.set_state(ck['rng']['np']); torch.set_rng_state(ck['rng']['torch'])
                torch.cuda.set_rng_state(ck['rng']['cuda']); gen.set_state(ck['rng']['sampler'])
            torch.cuda.reset_peak_memory_stats()
            for ep in range(start,epochs):
                model.train(); t0=time.perf_counter(); losses=[]
                for x,y in train_loader:
                    x=((x.to(device,non_blocking=True).float()/255)-MEAN.to(device))/STD.to(device)
                    x=x.contiguous(memory_format=torch.channels_last); y=y.to(device)
                    with torch.autocast('cuda',dtype=torch.float16):
                        loss=crit(model(x),y)
                    if not torch.isfinite(loss): raise FloatingPointError(f'non-finite loss at epoch {ep+1}')
                    opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
                    losses.append(loss.item())
                train_s=time.perf_counter()-t0; t1=time.perf_counter()
                metrics,probs=evaluate(model,val_loader,device)
                h=dict(epoch=ep+1,loss=float(np.mean(losses)),val_macro_F1=metrics['macro_F1'],val_accuracy=metrics['accuracy'],
                       train_seconds=train_s,val_seconds=time.perf_counter()-t1,lr=sched.get_last_lr()[0],
                       peak_reserved_gb=torch.cuda.max_memory_reserved()/1024**3)
                manifest['history'].append(h)
                if metrics['macro_F1']>best:
                    best,bad=metrics['macro_F1'],0
                    torch.save(dict(model=model.state_dict(),arch=spec['arch'],labels=LABELS,epoch=ep+1,val=metrics),run/'best.pt')
                    np.save(run/'val_probs_best.npy',probs); write_json(run/'val_metrics_best.json',dict(metrics,epoch=ep+1))
                else:
                    bad+=1
                torch.save(dict(model=model.state_dict(),opt=opt.state_dict(),sched=sched.state_dict(),scaler=scaler.state_dict(),
                                epoch=ep+1,best=best,bad=bad,rng=dict(py=random.getstate(),np=np.random.get_state(),torch=torch.get_rng_state(),
                                cuda=torch.cuda.get_rng_state(),sampler=gen.get_state())),run/'last.tmp')
                (run/'last.tmp').replace(run/'last.pt')
                write_json(run/'progress.json',dict(h,best=best,bad_epochs=bad,epochs=epochs,at=now()))
                write_json(mpath,dict(manifest,updated_at=now()))
                print(f"epoch {ep+1}/{epochs} loss {h['loss']:.4f} val macroF1 {h['val_macro_F1']:.4f} acc {h['val_accuracy']:.4f} "
                      f"train {train_s:.0f}s val {h['val_seconds']:.0f}s peak {h['peak_reserved_gb']:.2f}GB",flush=True)
                if a.mode=='full' and bad>=rc['patience']:
                    break
            hist=manifest['history']; b=max(hist,key=lambda h:(h['val_macro_F1'],-h['epoch']))
            manifest.update(status='COMPLETE',best_epoch=b['epoch'],val_macro_F1=b['val_macro_F1'],actual_epochs=len(hist),
                            stopped='patience' if len(hist)<epochs else 'epoch_ceiling',
                            peak_reserved_gb=max(h['peak_reserved_gb'] for h in hist),
                            eta_hours_full=(np.mean([h['train_seconds']+h['val_seconds'] for h in hist])*rc['epochs']/3600),
                            checkpoints={p.name:sha(p) for p in run.glob('*.pt')})
    except KeyboardInterrupt:
        manifest['status']='INTERRUPTED'; raise
    except Exception:
        manifest['status']='FAILED'; manifest['exceptions'].append(dict(at=now(),traceback=traceback.format_exc())); raise
    finally:
        manifest['updated_at']=now(); write_json(mpath,manifest); print('Run state:',manifest['status'],flush=True)


if __name__=='__main__':
    main()
