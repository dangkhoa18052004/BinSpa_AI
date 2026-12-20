"""RF-DETR-native losses and historical RF-DETR accumulation/optimizer/EMA.

Boundary checkpoints contain sampler position, RNG, live/EMA, AdamW, scheduler,
GradScaler, counters and locked input hashes. No YOLO loss/update code is used.
"""
import copy
import random
import numpy as np
import torch
from scripts.nb1_parent_context_v1.data import Inputs
from scripts.skin_multicondition_v1.adapters.torch_harness import ModelEMA
from .adapter import Adapter
from .common import *

def seed(value=2026):
    random.seed(value); np.random.seed(value); torch.manual_seed(value); torch.cuda.manual_seed_all(value)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False

def rng():
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all())

def restore_rng(r):
    random.setstate(r['python']); np.random.set_state(r['numpy']);torch.set_rng_state(r['torch'].cpu());torch.cuda.set_rng_state_all([t.cpu() for t in r['cuda']])

def cpu(x):
    if isinstance(x,torch.Tensor): return x.detach().cpu().clone()
    if isinstance(x,dict): return {k:cpu(v) for k,v in x.items()}
    if isinstance(x,list): return [cpu(v) for v in x]
    if isinstance(x,tuple): return tuple(cpu(v) for v in x)
    return copy.deepcopy(x)

class Engine:
    def __init__(self, seedvalue=2026, pretrained=True):
        self.seedvalue=int(seedvalue)
        self.cf=CF/f'seed{self.seedvalue}'
        seed(self.seedvalue)
        self.config=read_json(self.cf/'effective_config.json')
        self.adapter=Adapter(self.config['recipe'],self.seedvalue)
        self.model=self.adapter.build(pretrained).cuda()
        seed(self.seedvalue) # package import/build can change global TF32 flags
        self.optimizer=self.adapter.optimizer(self.model,self.config['recipe']['lr'])
        self.scheduler=torch.optim.lr_scheduler.LambdaLR(self.optimizer,lambda _:1.)
        self.scaler=torch.amp.GradScaler('cuda')
        self.ema=ModelEMA(self.model,decay=.993,warmups=100)
        self.position=0;self.calls=0;self.successful=0;self.skips=0
        self.order=read_jsonl(self.cf/'sample_order.jsonl')
        self.pool=read_jsonl(self.cf/'pool_manifest.jsonl')
        # RAM cache size changes I/O only. Current available RAM cannot fit full8GiB.
        self.inputs=Inputs(self.pool,self.order,limit_GiB=2.)
        self.optimizer.zero_grad(set_to_none=True)

    def batch(self,entries):
        items=self.inputs.cpu_batch(entries)
        images=[it['img'].cuda().float()/255 for it in items]
        targets=[dict(boxes=torch.as_tensor(it['boxes'],dtype=torch.float32,device='cuda'),labels=torch.as_tensor(it['cls'],dtype=torch.int64,device='cuda')) for it in items]
        for t in targets:
            assert ((t['boxes']>=0)&(t['boxes']<=1280)).all()
            assert not len(t['labels']) or (t['labels'].min()>=0 and t['labels'].max()<8)
        return images,targets,items

    def window(self, entries=None):
        entries=self.order[self.position:self.position+8] if entries is None else entries
        assert len(entries)==8
        self.model.train();self.adapter.set_train_mode(self.model)
        loss_values=[];components={};exposure=[];flags=[]
        t=time.perf_counter()
        for j in range(0,8,2):
            im,tg,items=self.batch(entries[j:j+2])
            with torch.autocast('cuda',dtype=torch.float16): losses=self.adapter.losses(self.model,im,tg)
            loss=sum(losses.values())
            assert torch.isfinite(loss).item(), 'nonfinite RF-DETR loss'
            self.scaler.scale(loss/4).backward()
            loss_values.append(float(loss.detach()))
            for k,v in losses.items(): components[k]=components.get(k,0)+float(v.detach())/4
            exposure.extend([dict(classes=it['cls'].tolist(),annotation_ids=it['ids'].tolist()) for it in items])
            flags.extend(it['flags'] for it in items)
        self.scaler.unscale_(self.optimizer)
        norm=torch.nn.utils.clip_grad_norm_(self.model.parameters(),.1)
        scale=self.scaler.get_scale()
        self.scaler.step(self.optimizer);self.scaler.update()
        skipped=self.scaler.get_scale()<scale
        assert skipped == (not torch.isfinite(norm).item())
        self.scheduler.step();self.ema.update(self.model)
        self.optimizer.zero_grad(set_to_none=True)
        self.calls+=1;self.skips+=int(skipped);self.successful+=int(not skipped);self.position+=8
        torch.cuda.synchronize()
        return dict(position=self.position,calls=self.calls,successful=self.successful,AMP_skips=self.skips,skipped=skipped,
            EMA_updates=self.ema.updates,loss=sum(loss_values)/4,components=components,
            grad_norm=None if not torch.isfinite(norm) else float(norm),scaler_before=scale,scaler_after=self.scaler.get_scale(),
            lr=[g['lr'] for g in self.optimizer.param_groups],seconds=time.perf_counter()-t,
            allocated_bytes=torch.cuda.memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),
            order=entries,exposure=exposure,augmentation=flags)

    def state(self):
        return dict(kind=VERSION,seed=self.seedvalue,model=cpu(self.model.state_dict()),ema=cpu(self.ema.module.state_dict()),ema_updates=self.ema.updates,
            optimizer=cpu(self.optimizer.state_dict()),scheduler=cpu(self.scheduler.state_dict()),scaler=cpu(self.scaler.state_dict()),rng=cpu(rng()),
            position=self.position,calls=self.calls,successful=self.successful,skips=self.skips,
            pool_sha256=sha(self.cf/'pool_manifest.jsonl'),order_sha256=sha(self.cf/'sample_order.jsonl'),config_sha256=sha(self.cf/'effective_config.json'))

    def save(self,path):
        path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
        tmp=path.with_suffix('.tmp');torch.save(self.state(),tmp);tmp.replace(path)

    def restore(self,path):
        ck=torch.load(path,map_location='cpu',weights_only=False)
        assert ck['kind']==VERSION and ck['seed']==self.seedvalue
        for key,f in [('pool_sha256','pool_manifest.jsonl'),('order_sha256','sample_order.jsonl'),('config_sha256','effective_config.json')]: assert ck[key]==sha(self.cf/f)
        self.model.load_state_dict(ck['model'],strict=True);self.ema.module.load_state_dict(ck['ema'],strict=True)
        self.ema.updates=ck['ema_updates'];self.optimizer.load_state_dict(ck['optimizer']);self.scheduler.load_state_dict(ck['scheduler']);self.scaler.load_state_dict(ck['scaler'])
        for k in ['position','calls','successful','skips']: setattr(self,k,ck[k])
        restore_rng(ck['rng']);self.optimizer.zero_grad(set_to_none=True)
        return ck
